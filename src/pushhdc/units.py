"""Ops that let evolution decide how the units of a sample group together.

With these ops, evolution picks the n-gram length, the gaps between the units
in a group and the region that the encoder looks at, so a person does not have
to. `hv_shift_units` lets a program combine each unit with the units a set
number of steps after it, and `hv_keep_units` lets it keep one stretch of
units and set the rest to zero. When the units are in order, as the positions
of a sequence are, a step goes from one unit to the next, so each unit has
at most one unit a set number of steps after it. When the units have
connections, as the atoms of a molecule do, a step follows a connection, and
the shift gives each unit the sum of all the units whose fewest steps from it
are that many. Keep needs units in order, so it is only there for them.
"""

from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np

from pushhdc.hypervector import HyperVector
from pushhdc.pyshgp.push.instruction import Instruction, SimpleInstruction


# a unit near the end has no unit `k` units after it. that unit becomes
# zeros, so the bundle does not include it. the shift does not wrap around,
# because that would join the end of a sequence to its start
def _shift_units(hv: HyperVector, k: int) -> tuple[HyperVector]:
    data = np.zeros_like(hv.data)
    units = data.shape[-2]
    data[..., : max(units - k, 0), :] = hv.data[..., k:, :]
    return (HyperVector(data),)


# the shift for units with connections. each unit gets the sum of the units
# whose fewest steps from it are exactly `k`, so each of them counts once,
# however many ways lead there. `steps` is -1 where a unit cannot reach
# another, so a `k` below 0 picks no unit, which keeps it from picking the
# units that cannot be reached. the sum is made in floats, which hold these
# sums exactly where int8 would wrap around, and then clipped the way
# `hv_bundle` clips
def _shift_along(
    hv: HyperVector, k: int, *, steps: np.ndarray
) -> tuple[HyperVector]:
    picked = (steps == k) if k >= 0 else np.zeros_like(steps, dtype=bool)
    sums = picked.astype(np.float32) @ hv.data.astype(np.float32)
    return (HyperVector(sums.clip(-127, 127).astype(np.int8)),)


def connected_ops(
    steps: np.ndarray,
) -> dict[Callable[..., Any], Callable[..., Any]]:
    """the ops to run in place of the ones for units in order, for a group of
    samples whose units have connections. `steps` holds the fewest steps
    between the units of each sample, shaped (samples, units, units), with
    -1 where a unit cannot reach another. a replay of a recorded program
    takes these in place of the ops it recorded."""
    return {_shift_units: partial(_shift_along, steps=steps)}


# the ints can come in either order, because Push gives the top int first and
# a program can easily push them the other way round. the range runs from the
# smaller int to the larger one with both ends included, so it always holds
# at least one unit
def _keep_units(hv: HyperVector, a: int, b: int) -> tuple[HyperVector]:
    data = np.zeros_like(hv.data)
    low, high = min(a, b), max(a, b) + 1
    data[..., low:high, :] = hv.data[..., low:high, :]
    return (HyperVector(data),)


def unit_instructions(in_order: bool = True) -> list[Instruction]:
    """the ops that combine and keep units. keep is only there when the units
    are in order, because with connections the number of a unit means
    nothing from one sample to the next. the shift holds the function for
    units in order, and an evaluator with `edges` runs the one from
    `connected_ops` in its place when it replays a program, so a program run
    straight in the interpreter shifts as if the units were in order."""
    shift = SimpleInstruction(
        "hv_shift_units",
        _shift_units,
        ["hypervector", "int"],
        ["hypervector"],
        0,
        docstring="Replace each unit with the sum of the units whose fewest "
        "steps from it are n, or with zeros if there are none. With units in "
        "order that is the one unit n units after it. The top int is n.",
    )
    keep = SimpleInstruction(
        "hv_keep_units",
        _keep_units,
        ["hypervector", "int", "int"],
        ["hypervector"],
        0,
        docstring="Keep the units from one top int to the other, ends "
        "included, and set the other units to zero.",
    )
    return [shift, keep] if in_order else [shift]
