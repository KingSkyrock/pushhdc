"""Tests for the random genes that `encoder_spawner` makes."""

import numpy as np
import pytest

from pushhdc.encoder_ops import encoder_instructions, encoder_spawner
from pushhdc.evaluation import Evaluator
from pushhdc.pyshgp.gp.genome import GeneSpawner
from pushhdc.pyshgp.push.atoms import Input, InstructionMeta
from tests.helpers import evaluator_on

# Tests


def test_samples_of_one_length_get_the_ints_of_a_plain_draw() -> None:
    """when all samples have the same length, a seed gives the same ints as
    plain draws from 0 to the last unit.

    fails if the draw still chooses a half there. choosing a half uses more
    random numbers, which would change every seeded run on samples of one
    length.
    """
    spawner = encoder_spawner(
        encoder_instructions(unit_ops=True),
        1,
        unit_ops=True,
        seen_reaches=np.full(4, 8),
    )
    # the int draw is the only maker of random ints that the spawner has
    draw = spawner.erc_generators[0]
    rng, plain = np.random.default_rng(0), np.random.default_rng(0)
    assert [draw(rng) for _ in range(50)] == [
        int(plain.integers(0, 8)) for _ in range(50)
    ]


def test_ints_fit_short_samples_and_still_reach_the_longest() -> None:
    """when most samples are much shorter than the longest, many new ints
    fall inside a short sample, and many still reach the far end of the
    longest sample.

    fails if every int is drawn from 0 to the last unit, because then few
    ints fit a short sample. fails if every int is a place in a sample,
    because then few ints reach the far end. also fails if a place can be
    one unit past the end of its sample, if the draw reads the lengths of
    test samples, or if empty samples are not left out, because an empty
    sample has no place to draw.
    """
    # evolution sees empty samples, samples of one unit and one long sample.
    # the only place in a sample of one unit is 0. the test samples are all
    # long, so a place in them is rarely 0
    lengths = np.array([0] * 10 + [1] * 9 + [100] * 81)
    evaluator = Evaluator(
        [np.ones((len(lengths), 100, 1))],
        np.zeros(len(lengths)),
        np.arange(20),
        seed=0,
        unit_ops=True,
        lengths=lengths,
    )
    # the int draw is the only maker of random ints that the spawner has
    draw = evaluator.spawner().erc_generators[0]
    rng = np.random.default_rng(0)
    ints = np.array([draw(rng) for _ in range(2000)])
    # about half of the ints are 0, and about a quarter are in the far half
    # of the long sample. each bug that the docstring names makes one of these
    # two shares much smaller
    assert np.mean(ints == 0) > 0.3
    assert np.mean(ints >= 50) > 0.15


@pytest.mark.parametrize("unit_ops", [True, False])
def test_all_inputs_together_come_as_often_as_one_op(unit_ops: bool) -> None:
    """with many inputs, a new gene is an input about as often as it is
    `hv_bind`, and every input shows up.

    fails if each input counts as much as one op, including when that is
    what the evaluator gives by default, because then most new genes are
    inputs. fails if the spawner knows of only one input, because then the
    other inputs never show up.
    """
    arity = 20
    spawner = evaluator_on(
        *[np.ones((4, 8, 1)) for _ in range(arity)], unit_ops=unit_ops
    ).spawner()
    rng = np.random.default_rng(0)
    genes = [spawner.random_gene(rng=rng) for _ in range(20000)]
    inputs = [gene.input_index for gene in genes if isinstance(gene, Input)]
    binds = sum(
        isinstance(gene, InstructionMeta) and gene.name == "hv_bind"
        for gene in genes
    )
    assert 0.8 < len(inputs) / binds < 1.25
    assert set(inputs) == set(range(arity))


@pytest.mark.parametrize("unit_ops", [True, False])
def test_one_input_gets_the_genes_that_pyshgp_would_make(
    unit_ops: bool,
) -> None:
    """with one input, a seed gives the same genes as pyshgp's own spawner
    with the same ops, literals and int draw.

    fails if the order or the weight of any kind of gene changes, because
    that would change every seeded run on data with one input.
    """
    ours = encoder_spawner(
        encoder_instructions(unit_ops),
        1,
        unit_ops=unit_ops,
        seen_reaches=np.full(4, 8),
    )
    theirs = GeneSpawner(
        n_inputs=1,
        instruction_set=ours.instruction_set,
        literals=ours.literals,
        erc_generators=ours.erc_generators,
    )
    our_rng, their_rng = np.random.default_rng(0), np.random.default_rng(0)
    assert [ours.random_gene(rng=our_rng) for _ in range(2000)] == [
        theirs.random_gene(rng=their_rng) for _ in range(2000)
    ]
    # the genes also use up the same random numbers, so what comes after
    # them in a run stays the same too
    assert our_rng.random() == their_rng.random()


@pytest.mark.parametrize("unit_ops", [True, False])
def test_turned_off_each_input_gets_the_genes_that_pyshgp_would_make(
    unit_ops: bool,
) -> None:
    """with `inputs_as_one_op=False` and several inputs, a seed gives the same
    genes as pyshgp's own spawner with the same inputs, ops, literals and
    int draw.

    fails if the evaluator does not pass the choice on, or if turning it off
    still counts all the inputs together as one op, because then a run that
    turns it off would not get pyshgp's genes.
    """
    ours = evaluator_on(
        *[np.ones((4, 8, 1)) for _ in range(3)], unit_ops=unit_ops
    ).spawner(inputs_as_one_op=False)
    theirs = GeneSpawner(
        n_inputs=3,
        instruction_set=ours.instruction_set,
        literals=ours.literals,
        erc_generators=ours.erc_generators,
    )
    our_rng, their_rng = np.random.default_rng(0), np.random.default_rng(0)
    assert [ours.random_gene(rng=our_rng) for _ in range(2000)] == [
        theirs.random_gene(rng=their_rng) for _ in range(2000)
    ]
    assert our_rng.random() == their_rng.random()
