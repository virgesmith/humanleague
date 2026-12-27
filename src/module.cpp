// module.cpp - skip if not a python build
#ifdef PYTHON_MODULE

#include "IPF.h"
#include "Integerise.h"
#include "QIS.h"
#include "QISI.h"
#include "Sobol.h"

#include "UnitTester.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>

#include <type_traits>

namespace nb = nanobind;

using namespace nb::literals;

template <typename... Args> using np_array = nb::ndarray<nb::numpy, Args...>;

namespace hl {

// nanobind won't convert a python sequence to an ndarray, and by default accepts any memory layout. The algorithms read
// the raw memory in C order, so input arrays must have this type, which only toInputArray should create.
template <typename T> using input_array = np_array<const T, nb::c_contig>;

// Accepts anything numpy can convert to an array, only copying if the type or layout differs
template <typename T> input_array<T> toInputArray(const nb::handle& obj) {
  static_assert(std::is_same_v<T, double> || std::is_same_v<T, int64_t>);
  // numpy would convert None to nan
  if (obj.is_none()) {
    throw nb::type_error("expected an array or sequence, got None");
  }
  const char* dtype = std::is_same_v<T, double> ? "float64" : "int64";
  input_array<T> a = nb::cast<input_array<T>>(nb::module_::import_("numpy").attr("ascontiguousarray")(obj, dtype));
  // NDArray divides by the size of each dimension
  if (a.size() == 0) {
    throw nb::value_error("array cannot be empty");
  }
  return a;
}

template <typename T> std::vector<T> toVector(const input_array<T>& a) {
  if (a.ndim() != 1) {
    throw nb::value_error(("cannot convert %%-dimensional array to vector"s % a.ndim()).c_str());
  }
  return std::vector<T>(a.data(), a.data() + a.size());
}

template <typename T> NDArray<T> toNDArray(const input_array<T>& np) {
  NDArray<T> tmp(std::vector<int64_t>(np.shape_ptr(), np.shape_ptr() + np.ndim()));
  std::copy(np.data(), np.data() + np.size(), tmp.begin());
  return tmp;
}

// The result refers to the array's memory, so must not outlive it
template <typename T> const NDArray<T> asNDArray(const input_array<T>& np) {
  return NDArray<T>(std::vector<int64_t>(np.shape_ptr(), np.shape_ptr() + np.ndim()), const_cast<T*>(np.data()));
}

template <typename T, typename... Args> np_array<T, Args...> fromNDArray(const NDArray<T>& a) {
  T* data = new T[a.storageSize()];
  std::copy(a.rawData(), a.rawData() + a.storageSize(), data);
  nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<T*>(p); });
  std::vector<size_t> shape(a.sizes().begin(), a.sizes().end());
  return np_array<T, Args...>(data, shape.size(), shape.data(), owner);
}

std::vector<std::vector<int64_t>> collect_indices(const nb::iterable& iterable) {
  std::vector<std::vector<int64_t>> indices;

  for (const auto& elem : iterable) {
    int64_t scalar;
    if (nb::try_cast<int64_t>(elem, scalar)) {
      // covers python ints as well as numpy integer scalars (e.g. np.int64)
      indices.push_back(std::vector<int64_t>(1, scalar));
    } else if (nb::isinstance<nb::iterable>(elem)) {
      // TODO must be an easier way???
      std::vector<int64_t> index;
      for (const auto& item : elem) {
        index.push_back(nb::cast<int64_t>(item));
      }
      indices.push_back(index);
    } else {
      throw nb::value_error("unexpected type for index");
    }
  }
  return indices;
}

template <typename T> std::vector<NDArray<T>> collect_marginals(const nb::iterable& iterable) {
  std::vector<NDArray<T>> marginals;

  for (const auto& elem : iterable) {
    marginals.emplace_back(toNDArray<T>(toInputArray<T>(elem)));
  }
  return marginals;
}

nb::list flatten(const nb::object& pop_obj) {

  auto warnings = nb::module_::import_("warnings");
  warnings.attr("warn")("humanleague.flatten is deprecated, consider using humanleague.tabulate_individuals instead.");

  const input_array<int64_t> a = toInputArray<int64_t>(pop_obj);
  const NDArray<int64_t> array = asNDArray<int64_t>(a);

  size_t pop = 0;
  for (Index i(array.sizes()); !i.end(); ++i) {
    pop += array[i];
  }

  const std::vector<std::vector<int>>& list = listify(pop, array);
  nb::list outer;
  for (size_t i = 0; i < array.dim(); ++i) {
    nb::list inner;
    for (size_t j = 0; j < list[i].size(); ++j) {
      inner.append(list[i][j]);
    }
    outer.append(inner);
  }
  return outer;
}

nb::tuple integerise1d(const nb::object& frac, int pop) {
  if (pop < 0) {
    throw nb::value_error("population cannot be negative");
  }

  // convert np_array to vector and normalise it to get probabilities
  std::vector<double> prob = toVector<double>(toInputArray<double>(frac));

  // ensure all values are finite (negative values are permitted)
  for (auto x : prob) {
    if (!std::isfinite(x)) {
      throw nb::value_error(("Invalid value in input: %%"s % x).c_str());
    }
  }

  double sum = std::accumulate(prob.begin(), prob.end(), 0.0);
  for (double& p : prob) {
    p /= sum;
  }
  double var = 0.0;
  const std::vector<int>& freq = integeriseMarginalDistribution(prob, pop, var);

  nb::dict stats;
  stats["conv"] = true; // always converges, but including for consistency
  stats["rmse"] = var;

  return nb::make_tuple(np_array<int, nb::ro>(freq.data(), {freq.size()}), stats);
}

class SobolGenerator {
public:
  SobolGenerator(size_t dim, size_t nSkip = 0) : m_sobol(dim, nSkip) {}

  np_array<nb::numpy, double> next() {
    double* data = new double[m_sobol.dim()];
    // Delete 'data' when the 'owner' capsule expires
    nb::capsule owner(data, [](void* p) noexcept { delete[] (double*)p; });

    try {
      const std::vector<uint32_t>& buf = m_sobol.buf();
      std::transform(buf.cbegin(), buf.cend(), data, [](uint64_t i) { return i * Sobol::SCALE; });
      return np_array<nb::numpy, double>(data, {m_sobol.dim()}, owner);
    } catch (const std::runtime_error&) {
      throw nb::stop_iteration();
    }
  }

  SobolGenerator& iter() { return *this; }

private:
  Sobol m_sobol;
};

nb::tuple integerise(const nb::object& seed_obj) {
  const input_array<double> npseed = toInputArray<double>(seed_obj);
  const NDArray<double> seed = asNDArray<double>(npseed); // shallow copy
  Integeriser integeriser(seed);
  nb::dict stats;
  stats["conv"] = integeriser.conv();
  stats["rmse"] = integeriser.rmse();
  return nb::make_tuple(fromNDArray<int64_t>(integeriser.result()), stats);
}

nb::tuple ipf(const nb::object& seed_obj, const nb::iterable& index_iter, const nb::iterable& marginal_iter) {
  const input_array<double> seed = toInputArray<double>(seed_obj);
  std::vector<std::vector<int64_t>> indices = collect_indices(index_iter);
  std::vector<NDArray<double>> marginals = collect_marginals<double>(marginal_iter);
  if (indices.size() != marginals.size())
    throw nb::value_error("index and marginals lists differ in size");

  IPF<double> ipf(indices, marginals);
  const NDArray<double>& result = ipf.solve(asNDArray<double>(seed));

  nb::dict stats;
  stats["conv"] = ipf.conv();
  stats["pop"] = ipf.population();
  stats["iterations"] = ipf.iters();
  stats["maxError"] = ipf.maxError();
  return nb::make_tuple(fromNDArray<double>(result), stats);
}

nb::tuple qis(const nb::iterable& index_iter, const nb::iterable& marginal_iter, int64_t skips) {
  std::vector<std::vector<int64_t>> indices = collect_indices(index_iter);
  std::vector<NDArray<int64_t>> marginals = collect_marginals<int64_t>(marginal_iter);
  if (indices.size() != marginals.size())
    throw nb::value_error("index and marginals lists differ in size");

  QIS qis(indices, marginals, skips);
  const NDArray<int64_t>& result = qis.solve();
  const NDArray<double>& expect = qis.expectation();

  nb::dict stats;
  stats["expectation"] = fromNDArray<double>(expect);
  stats["conv"] = qis.conv();
  stats["pop"] = qis.population();
  stats["chiSq"] = qis.chiSq();
  stats["pValue"] = qis.pValue();
  stats["degeneracy"] = qis.degeneracy();
  return nb::make_tuple(fromNDArray<int64_t>(result), stats);
}

nb::tuple qisi(const nb::object& seed_obj, const nb::iterable& index_iter, const nb::iterable& marginal_iter,
               int64_t skips) {
  const input_array<double> seed = toInputArray<double>(seed_obj);
  std::vector<std::vector<int64_t>> indices = collect_indices(index_iter);
  std::vector<NDArray<int64_t>> marginals = collect_marginals<int64_t>(marginal_iter);
  if (indices.size() != marginals.size())
    throw nb::value_error("index and marginals lists differ in size");

  QISI qisi(indices, marginals, skips);
  const NDArray<int64_t>& result = qisi.solve(asNDArray<double>(seed));

  nb::dict stats;
  stats["expectation"] = fromNDArray<double>(qisi.expectation());
  stats["conv"] = qisi.conv();
  stats["pop"] = qisi.population();
  stats["chiSq"] = qisi.chiSq();
  stats["pValue"] = qisi.pValue();
  stats["degeneracy"] = qisi.degeneracy();

  return nb::make_tuple(fromNDArray<int64_t>(result), stats);
}

nb::dict unittest() {
  const unittest::Logger& log = unittest::run();

  nb::dict result;
  result["nTests"] = log.testsRun;
  result["nFails"] = log.testsFailed;
  result["errors"] = log.errors;

  return result;
}

} // namespace hl

NB_MODULE(humanleague_ext, m) {

#include "docstr.inl"

  m.doc() = module_docstr;

  m.def("flatten", hl::flatten, flatten_docstr, "pop"_a)
      .def("integerise", hl::integerise1d, integerise1d_docstr, "frac"_a, "pop"_a)
      .def("integerise", hl::integerise, integerise_docstr, "pop"_a)
      .def("ipf", hl::ipf, ipf_docstr, "seed"_a, "indices"_a, "marginals"_a)
      .def("qis", hl::qis, qis_docstr, "indices"_a, "marginals"_a, "skips"_a)
      .def(
          "qis",
          [](const nb::iterable& indices, const nb::iterable& marginals) { return hl::qis(indices, marginals, 0); },
          qis2_docstr, "indices"_a, "marginals"_a)
      .def("qisi", hl::qisi, qisi_docstr, "seed"_a, "indices"_a, "marginals"_a, "skips"_a)
      .def(
          "qisi",
          [](const nb::object& seed, const nb::iterable& indices, const nb::iterable& marginals) {
            return hl::qisi(seed, indices, marginals, 0);
          },
          qisi2_docstr, "seed"_a, "indices"_a, "marginals"_a)
      .def("_unittest", hl::unittest, unittest_docstr);

  nb::class_<hl::SobolGenerator>(m, "SobolSequence")
      .def(nb::init<size_t, size_t>(), SobolSequence_init2_docstr, "dim"_a, "skips"_a)
      .def(nb::init<size_t>(), SobolSequence_init1_docstr, "dim"_a)
      .def("__iter__", &hl::SobolGenerator::iter, "__iter__ dunder")
      .def("__next__", &hl::SobolGenerator::next, "__next__ dunder");
}

#endif
