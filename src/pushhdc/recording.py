"""Runs a Push program one time and replays its hv ops on many batches.

The evaluator runs each program on many batches of samples, one batch for each
sample length, and stepping through the Push interpreter is slow. No op
decides what to do from the values of an hv or from how many units it has, so
the program takes the same steps on every batch. The interpreter therefore
runs the program only once, on stand-in hvs that record each op, and numpy
then repeats the recorded ops on every batch. The result is the same as a full
run on each batch, except that ops whose result never reaches the output are
skipped.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pushhdc.hypervector import HyperVector
from pushhdc.inputs import Lookup
from pushhdc.pyshgp.push.instruction import Instruction, SimpleInstruction
from pushhdc.pyshgp.push.instruction_set import InstructionSet
from pushhdc.pyshgp.push.interpreter import PushInterpreter
from pushhdc.pyshgp.push.program import Program
from pushhdc.pyshgp.utils import Token


# steps and recordings compare by identity, because a generated comparison
# would compare their stand-in hvs, and a stand-in has no data to compare. a
# step is also a key in `replay`, which needs a step to equal only itself
@dataclass(eq=False)
class Step:
    """one op that the program did, with the function that does it and its
    arguments. an argument is a `StandIn` hv or a value from another stack,
    for example an int. `reads` is how many times later steps and the output
    read its results."""

    f: Callable[..., Any]
    args: tuple[Any, ...]
    reads: int = 0


class StandIn(HyperVector):
    """a stand-in hv. it is result number `index` of `step`, or input number
    `index` if `step` is none. it is a `HyperVector`, so the interpreter puts
    it on the hypervector stack."""

    def __init__(self, step: Step | None, index: int) -> None:
        self.step = step
        self.index = index


@dataclass(frozen=True, eq=False)
class Recording:
    """the steps that lead to the hv a program leaves, in the order that the
    program did them, and the stand-in of that hv."""

    steps: list[Step]
    output: StandIn


def record_ops(
    program: Program, instructions: InstructionSet
) -> tuple[Recording | None, int]:
    """the ops of `program` and the program's cost. the recording is none
    when the program leaves no hv."""
    steps: list[Step] = []
    interpreter = PushInterpreter(_recording_instructions(instructions, steps))
    inputs = [StandIn(None, i) for i in range(program.signature.arity)]
    [output] = interpreter.run(program, inputs)
    if output is Token.no_stack_item:
        return None, interpreter.cost
    # counts the reads of each step that leads to the output. the arguments
    # of a step get counted at its first read only, because a replay does
    # each step one time
    todo = [output]
    while todo:
        step = todo.pop().step
        if step is not None:
            step.reads += 1
            if step.reads == 1:
                todo.extend(a for a in step.args if isinstance(a, StandIn))
    used = [step for step in steps if step.reads > 0]
    return Recording(used, output), interpreter.cost


def replay(
    recording: Recording,
    inputs: Sequence[HyperVector | Lookup],
    swaps: Mapping[Callable[..., Any], Callable[..., Any]] | None = None,
) -> HyperVector:
    """the hv that the recorded program leaves for `inputs`. `swaps` maps the
    function of an op to a function to run in its place, which lets the
    evaluator give an op what it needs to know about these samples, for
    example the connections between their units."""
    swaps = swaps or {}
    # the results of each step are kept until the last read, so no hv stays
    # in memory longer than it must
    results: dict[Step, tuple[HyperVector, ...]] = {}
    reads_left: dict[Step, int] = {}

    def read(hv: StandIn) -> HyperVector:
        if hv.step is None:
            batch = inputs[hv.index]
            # the hvs of a `Lookup` get made at each read, so they stay in
            # memory only while the step that reads them needs them
            if isinstance(batch, Lookup):
                return HyperVector(batch.array())
            return batch
        step = hv.step
        value = results[step][hv.index]
        reads_left[step] -= 1
        if reads_left[step] == 0:
            del results[step], reads_left[step]
        return value

    # each step comes after the steps it reads, because the program did them
    # in this order
    for step in recording.steps:
        args = [read(a) if isinstance(a, StandIn) else a for a in step.args]
        results[step] = swaps.get(step.f, step.f)(*args)
        reads_left[step] = step.reads
    return read(recording.output)


# a copy of `instructions` where each op that takes an hv adds a step to
# `steps` and gives back stand-ins, while each op that takes no hv stays as
# it is
def _recording_instructions(
    instructions: InstructionSet, steps: list[Step]
) -> InstructionSet:
    recording = InstructionSet(type_library=instructions.type_library)
    for name, instruction in instructions.items():
        takes = getattr(instruction, "input_stacks", [])
        recording[name] = (
            _recording_op(instruction, steps)
            if "hypervector" in takes
            else instruction
        )
    return recording


# an op that takes an hv and gives a value to another stack could change what
# the program does next, so it cannot be recorded. a recording also needs
# each op that takes hvs to never choose what to do by their values. the hv
# ops never do, so only the stacks get checked here
def _recording_op(
    instruction: Instruction, steps: list[Step]
) -> SimpleInstruction:
    gives = getattr(instruction, "output_stacks", [])
    if not isinstance(instruction, SimpleInstruction) or any(
        stack != "hypervector" for stack in gives
    ):
        raise ValueError(
            f"{instruction.name} cannot be recorded, because only ops that "
            "take hvs and give only hvs can be recorded"
        )

    def record_step(*args: Any) -> tuple[StandIn, ...]:
        step = Step(instruction.f, args)
        steps.append(step)
        return tuple(StandIn(step, i) for i in range(len(gives)))

    return SimpleInstruction(
        instruction.name,
        record_step,
        instruction.input_stacks,
        gives,
        instruction.code_blocks,
        cost=instruction.cost,
    )
