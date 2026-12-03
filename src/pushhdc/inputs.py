"""The inputs of an evaluator, and how they get cut for each sample length.

An input holds an hv for each unit of each sample, shaped (samples, units,
dimension), either as an array or as a `Lookup` that makes the hvs of the
units only while a program reads them. Samples can have different numbers of
units, and a program runs on all the samples of one length together, so the
evaluator cuts its inputs into one part for each length. The units of a
sample can also have connections, for example the bonds between the atoms of
a molecule, and then each part also holds the fewest steps between its units.
"""

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np

from pushhdc.hypervector import HyperVector


class SameLength(NamedTuple):
    """a group of samples that share one length, which a program runs on
    together. `places` gives the place of each sample in the `rows` that
    `by_length` got, and `inputs` holds their inputs cut to that length. a
    `Lookup` stays a `Lookup`, so the hvs of its units get made only while a
    program reads them. for samples whose units have connections, `steps`
    holds the fewest steps from each of their units to each other unit (see
    `fewest_steps`), shaped (samples, length, length), and it is none when
    the units are in order."""

    places: np.ndarray
    inputs: "list[HyperVector | Lookup]"
    steps: np.ndarray | None = None


class Lookup:
    """an input given as one hv for each symbol and the symbol at each unit.
    the padded (samples, units, dimension) array holds a copy of a symbol's hv
    at every unit up to the longest sample, so it can be much bigger than the
    hvs and symbols, and a `Lookup` never builds it.

    unit u of sample i is `hvs[symbols[i, u]]`. `hvs` has one row for each
    symbol, and `symbols` is shaped (samples, units), or (1, units) for an
    input that every sample shares. a cut of a `Lookup` is a `Lookup` too, and
    the evaluator makes the hv of each unit only while a program reads the
    input, so the evaluator and its copies in worker processes stay small.
    with `lengths`, it makes only the units within each length. the symbols
    past each length are never read, but each must still pick an hv, for
    example 0.
    """

    # the evaluator reads an input the way it reads an array, through `ndim`,
    # `shape`, `len` and cuts
    ndim = 3

    def __init__(self, hvs: np.ndarray, symbols: np.ndarray) -> None:
        hvs, symbols = np.asarray(hvs), np.asarray(symbols)
        if hvs.ndim != 2 or symbols.ndim != 2:
            raise ValueError(
                "hvs must have one row for each symbol, and symbols must be "
                "shaped (samples, units)"
            )
        # numpy would take -1 as the last hv with no error
        if not np.issubdtype(symbols.dtype, np.integer) or (
            symbols.size > 0
            and (symbols.min() < 0 or symbols.max() >= len(hvs))
        ):
            raise ValueError(
                f"symbols must pick one of the {len(hvs)} hvs, so they must be "
                f"whole numbers from 0 to {len(hvs) - 1}"
            )
        self.hvs = hvs
        self.symbols = symbols
        self.shape = (*symbols.shape, hvs.shape[1])

    def __len__(self) -> int:
        return len(self.symbols)

    # the evaluator reads an input in cuts of samples and units. a cut keeps
    # the same hvs and only the symbols of those units
    def __getitem__(self, key: Any) -> "Lookup":
        return Lookup(self.hvs, self.symbols[key])

    def array(self) -> np.ndarray:
        """the hv of each unit, shaped (samples, units, dimension)."""
        return np.asarray(self.hvs[self.symbols])


def checked_lengths(
    inputs: Sequence[np.ndarray | Lookup],
    lengths: Sequence[int] | np.ndarray | None,
) -> np.ndarray:
    """the number of units of each sample in `inputs`, as an array. it first
    checks that each input is shaped (samples, units, dimension). with no
    `lengths`, every sample has all the units."""
    if any(batch.ndim != 3 for batch in inputs):
        raise ValueError("inputs must be shaped (samples, units, dimension)")
    count = max(len(batch) for batch in inputs)
    units = inputs[0].shape[1]
    lengths = np.full(count, units) if lengths is None else np.asarray(lengths)
    if (
        not np.issubdtype(lengths.dtype, np.integer)
        or lengths.shape != (count,)
        or lengths.min() < 0
        or lengths.max() > units
    ):
        raise ValueError(
            f"lengths must give each of the {count} samples in the inputs "
            f"a whole number of units from 0 to {units}"
        )
    return lengths


def fewest_steps(edges: Sequence[Any], lengths: np.ndarray) -> list[np.ndarray]:
    """for each sample, the fewest steps along its connections from each of
    its units to each other unit, shaped (length, length), with -1 where a
    unit cannot reach the other. `edges[i]` holds the connections of sample
    i as pairs (a, b), each meaning that unit b is one step after unit a. it
    first checks that the pairs fit the samples."""
    if len(edges) != len(lengths):
        raise ValueError(
            f"edges must give the connections of each of the {len(lengths)} "
            "samples in the inputs"
        )
    out = []
    for given, length in zip(edges, lengths, strict=True):
        pairs = np.asarray(given)
        # a sample with no connections can give an empty list
        if pairs.ndim == 1 and pairs.size == 0:
            pairs = np.empty((0, 2), dtype=int)
        if (
            not np.issubdtype(pairs.dtype, np.integer)
            or pairs.ndim != 2
            or pairs.shape[1] != 2
            or (pairs.size > 0 and (pairs.min() < 0 or pairs.max() >= length))
        ):
            raise ValueError(
                "the edges of each sample must be pairs of its units, so each "
                "must be a whole number from 0 to one less than its length"
            )
        connected = np.zeros((length, length), dtype=bool)
        connected[pairs[:, 0], pairs[:, 1]] = True
        # the fewest steps are at most one less than the length, so a small
        # int type keeps the many copies of the evaluator small
        steps = np.full(
            (length, length), -1, np.int8 if length <= 128 else np.int16
        )
        # row a of `newest` marks the units first reached from unit a in the
        # last step. one more step reaches the units right after them
        reached = np.eye(length, dtype=bool)
        newest = reached.copy()
        step = 0
        while newest.any():
            steps[newest] = step
            newest = (newest @ connected) & ~reached
            reached |= newest
            step += 1
        out.append(steps)
    return out


def reaches(lengths: np.ndarray, steps: list[np.ndarray] | None) -> np.ndarray:
    """how far each sample reaches, which is one more than the most steps from
    one of its units to another that it can reach, or 0 for an empty sample.
    a shift by this many steps or more gives only zeros. for units in order,
    with no `steps`, a sample reaches as far as its length."""
    if steps is None:
        return lengths
    return np.array([int(s.max()) + 1 if s.size else 0 for s in steps])


def by_length(
    inputs: Sequence[np.ndarray | Lookup],
    lengths: np.ndarray,
    rows: np.ndarray,
    steps: list[np.ndarray] | None = None,
) -> list[SameLength]:
    """the samples in `rows` put together by length, with each of their inputs
    cut to that length. an input that all samples share keeps its one row.
    `steps` gives the fewest steps between the units of each sample, from
    `fewest_steps`, or none for units in order."""
    out = []
    for length in np.unique(lengths[rows]):
        places = np.flatnonzero(lengths[rows] == length)
        cut = [
            batch[:, :length]
            if len(batch) == 1
            else batch[rows[places], :length]
            for batch in inputs
        ]
        out.append(
            SameLength(
                places,
                [
                    batch if isinstance(batch, Lookup) else HyperVector(batch)
                    for batch in cut
                ],
                None
                if steps is None
                else np.stack([steps[row] for row in rows[places]]),
            )
        )
    return out
