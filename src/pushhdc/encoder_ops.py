"""The ops that an encoder program can use, what each op costs, how evolution
makes random genes from them, and how a genome prints as a program."""

from typing import Any

import numpy as np

from pushhdc.push_hdc import hdc_instruction_set
from pushhdc.pyshgp.gp.genome import GeneSpawner, genome_to_code
from pushhdc.pyshgp.push.instruction_set import InstructionSet
from pushhdc.units import unit_instructions

# ops that only move data, leave units out or copy an hv have no cost.
# hardware does them with wiring and no arithmetic, and it can use the same hv
# again in place of a copy
_FREE_OPS = {"hv_permute", "hv_shift_units", "hv_keep_units", "hypervector_dup"}


def encoder_instructions(
    unit_ops: bool, *, in_order: bool = True, shift_adds: bool = False
) -> InstructionSet:
    """the ops that an encoder program can use, with their costs. an encoder
    only needs the hv ops, because measuring similarity is the classifier's
    job, and every op that does arithmetic costs the same. with `unit_ops`,
    it also gets the ops that combine and keep units, and `hypervector_dup`.
    when the units have connections in place of an order, `in_order` is
    false and keep is left out. `shift_adds` says that some unit has more
    than one unit the same number of steps after it, so the shift adds hvs
    and costs as much as a bundle."""
    instructions = hdc_instruction_set(register_core=False)
    instructions.unregister("hv_cosine_sim")
    if unit_ops:
        instructions.register_list(unit_instructions(in_order))
        # lets a program use one result more than once without making it
        # again
        instructions.register_core_by_name("hypervector_dup$")
    free = (_FREE_OPS - {"hv_shift_units"}) if shift_adds else _FREE_OPS
    for name, instruction in instructions.items():
        instruction.cost = 0 if name in free else 1
    return instructions


def largest_int(seen_reaches: np.ndarray) -> int:
    """the largest int that a new gene gets with `unit_ops`, which is the
    most steps that a shift can take and still give something. for units in
    order, that is the place of the last unit in the longest sample.
    `seen_reaches` gives how far each sample that evolution sees reaches (see
    `pushhdc.inputs.reaches`)."""
    return int(seen_reaches.max()) - 1


def encoder_spawner(
    instructions: InstructionSet,
    arity: int,
    *,
    unit_ops: bool,
    seen_reaches: np.ndarray,
) -> GeneSpawner:
    """makes random genes from `instructions` for a program with `arity`
    inputs. with `unit_ops`, the genes also hold random ints from 0 to
    `largest_int`. `seen_reaches` gives how far each sample that evolution
    sees reaches, which for units in order is its number of units."""
    if unit_ops:
        # the unit ops read ints as shift distances and as the ends of a
        # range, and `hv_permute` reads the same ints. half of the ints are
        # drawn from 0 to the most steps that a shift can take in the sample
        # that reaches farthest, so that a program can reach the far end of
        # long samples or find where samples end. the other half are drawn
        # below the reach of a random sample, which for units in order is a
        # place inside it, so that short shifts and ranges that fit a typical
        # sample stay common even when most samples reach much less far than
        # the farthest
        largest = largest_int(seen_reaches)
        # an empty sample has no place, so it is left out
        nonempty = seen_reaches[seen_reaches > 0]
        # when every sample is either empty or reaches as far as the
        # farthest, both halves would draw from the same range, so the draw
        # skips the choice between them. that way a seed gives exactly the
        # ints of a plain draw from 0 to the largest int
        one_reach = bool((nonempty == largest + 1).all())

        def draw(rng: np.random.Generator) -> int:
            if one_reach or rng.random() < 0.5:
                return int(rng.integers(0, largest + 1))
            return int(rng.integers(0, nonempty[rng.integers(len(nonempty))]))

        return GeneSpawner(
            n_inputs=arity,
            instruction_set=instructions,
            literals=[],
            erc_generators=[draw],
        )
    # without unit ops, `hv_permute` is the only op that reads ints. a
    # literal 1 is enough, because a program that permutes several times adds
    # up its shifts and so can reach any shift
    return GeneSpawner(
        n_inputs=arity,
        instruction_set=instructions,
        literals=[1],
        erc_generators=[],
    )


def program_text(genome: Any) -> str:
    """the Push program of a genome as text, for example
    `(input_0 2 hv_permute)`."""
    return str(genome_to_code(genome).pretty_str())
