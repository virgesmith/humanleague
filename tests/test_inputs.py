"""The functions must give the same result however the values are passed: list, tuple, or an array of any layout"""

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

import humanleague as hl


def _to_tuple(x: Any) -> Any:
    return tuple(_to_tuple(i) for i in x) if isinstance(x, list) else x


def _read_only(a: npt.NDArray) -> npt.NDArray:
    a = a.copy()
    a.flags.writeable = False
    return a


def _strided(a: npt.NDArray) -> npt.NDArray:
    padded = np.full([2 * n for n in a.shape], -1, dtype=a.dtype)
    every_other = (slice(None, None, 2),) * a.ndim
    padded[every_other] = a
    return padded[every_other]


ARRAY_LAYOUTS = {
    "read_only": _read_only,
    "transposed": lambda a: a.T.copy().T,
    "strided": _strided,
    "reversed": lambda a: a[::-1].copy()[::-1],
}
SEQUENCES = {"list": lambda a: a.tolist(), "tuple": lambda a: _to_tuple(a.tolist())}

any_layout = pytest.mark.parametrize("convert", ARRAY_LAYOUTS.values(), ids=ARRAY_LAYOUTS.keys())
any_input = pytest.mark.parametrize(
    "convert", (ARRAY_LAYOUTS | SEQUENCES).values(), ids=(ARRAY_LAYOUTS | SEQUENCES).keys()
)

Convert = Callable[[npt.NDArray], Any]

# not symmetric, so that reading the values in the wrong order changes the result
POPULATION = np.array(
    [[[7, 1], [2, 8], [3, 4]], [[5, 5], [9, 1], [6, 2]], [[1, 3], [4, 4], [8, 7]], [[2, 6], [1, 9], [5, 3]]]
)
SEED = POPULATION / 10
INDICES = [[0, 1], [1, 2]]
MARGINALS = [POPULATION.sum(axis=2), POPULATION.sum(axis=0)]


@any_input
def test_ipf_inputs(convert: Convert) -> None:
    marginals = [m.astype(float) for m in MARGINALS]
    expected, _ = hl.ipf(SEED, INDICES, marginals)
    assert np.allclose(expected.sum(axis=2), MARGINALS[0])
    assert np.array_equal(hl.ipf(convert(SEED), INDICES, marginals)[0], expected)
    assert np.array_equal(hl.ipf(SEED, INDICES, [convert(m) for m in marginals])[0], expected)


@any_input
def test_qis_inputs(convert: Convert) -> None:
    expected, _ = hl.qis(INDICES, MARGINALS)
    assert np.array_equal(expected.sum(axis=2), MARGINALS[0])
    assert np.array_equal(hl.qis(INDICES, [convert(m) for m in MARGINALS])[0], expected)


@any_input
def test_qisi_inputs(convert: Convert) -> None:
    expected, _ = hl.qisi(SEED, INDICES, MARGINALS)
    assert np.array_equal(expected.sum(axis=2), MARGINALS[0])
    assert np.array_equal(hl.qisi(convert(SEED), INDICES, MARGINALS)[0], expected)
    assert np.array_equal(hl.qisi(SEED, INDICES, [convert(m) for m in MARGINALS])[0], expected)


@any_input
def test_integerise_inputs(convert: Convert) -> None:
    frac = np.array([0.1, 0.2, 0.3, 0.4])
    assert np.array_equal(hl.integerise(convert(frac), 11)[0], [1, 2, 3, 5])

    pop = np.outer([25, 5, 10, 10], [3, 12, 20, 15]) / 50
    expected, _ = hl.integerise(pop)
    assert np.array_equal(expected.sum(axis=1), [25, 5, 10, 10])
    assert np.array_equal(hl.integerise(convert(pop))[0], expected)


@any_input
@pytest.mark.filterwarnings("ignore:humanleague.flatten is deprecated:UserWarning")
def test_flatten_inputs(convert: Convert) -> None:
    assert hl.flatten(convert(POPULATION)) == hl.flatten(POPULATION)


@any_layout
def test_tabulate_inputs(convert: Convert) -> None:
    counts = hl.tabulate_counts(convert(POPULATION))
    assert all(counts[index] == n for index, n in np.ndenumerate(POPULATION))

    individuals = hl.tabulate_individuals(convert(POPULATION))
    assert individuals.equals(hl.tabulate_individuals(POPULATION))


def test_marginals_from_dataframe() -> None:
    df = pd.DataFrame(MARGINALS[0].tolist())
    expected, _ = hl.qis(INDICES, MARGINALS)
    assert np.array_equal(hl.qis(INDICES, [df.to_numpy(), MARGINALS[1]])[0], expected)


def test_seed_is_not_modified() -> None:
    seed = SEED.copy()
    hl.ipf(seed, INDICES, [m.astype(float) for m in MARGINALS])
    hl.qisi(seed, INDICES, MARGINALS)
    assert np.array_equal(seed, SEED)


def test_none_rejected() -> None:
    none: Any = None
    with pytest.raises(TypeError):
        hl.integerise(none)
    with pytest.raises(TypeError):
        hl.ipf(none, INDICES, MARGINALS)
    with pytest.raises(TypeError):
        hl.qis(INDICES, [none, none])


# these used to crash the interpreter
@pytest.mark.parametrize("empty", [[], np.array([]), np.zeros((0, 3))], ids=["list", "1d", "2d"])
@pytest.mark.filterwarnings("ignore:humanleague.flatten is deprecated:UserWarning")
def test_empty_rejected(empty: Any) -> None:
    with pytest.raises(ValueError):
        hl.integerise(empty)
    with pytest.raises(ValueError):
        hl.integerise(empty, 3)
    with pytest.raises(ValueError):
        hl.ipf(empty, INDICES, MARGINALS)
    with pytest.raises(ValueError):
        hl.qis([0, 1], [empty, empty])
    with pytest.raises(ValueError):
        hl.flatten(empty)
