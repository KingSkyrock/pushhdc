"""Tests for samples whose units have connections, given by `edges`."""

from typing import Any

import numpy as np
import pytest

from pushhdc.evaluation import Evaluator
from pushhdc.inputs import Lookup
from tests.helpers import evaluator_on, genome, samples_of_many_lengths

# Helpers


# the connections of units in order, each unit to the next one
def in_order(lengths: np.ndarray) -> list[np.ndarray]:
    return [
        np.array([(u, u + 1) for u in range(length - 1)], dtype=int).reshape(
            -1, 2
        )
        for length in lengths
    ]


# connections that go both ways, from pairs given one way
def both_ways(pairs: list[tuple[int, int]]) -> np.ndarray:
    return np.array(pairs + [(b, a) for a, b in pairs], dtype=int)


# random graphs of 1 to 8 units, with labels from 0 to 3 at each unit and 0
# past each length. connections go both ways, as bonds in a molecule do
def random_graphs(
    rng: np.random.Generator, count: int
) -> tuple[np.ndarray, np.ndarray, list[Any]]:
    lengths = rng.integers(1, 9, size=count)
    labels = np.zeros((count, 8), dtype=int)
    edges: list[Any] = []
    for i, length in enumerate(lengths):
        labels[i, :length] = rng.integers(0, 4, size=length)
        pairs = [
            (a, b)
            for a in range(length)
            for b in range(a + 1, length)
            if rng.random() < 0.4
        ]
        edges.append(both_ways(pairs).reshape(-1, 2))
    return labels, lengths, edges


# the hv of each of the 4 labels
def label_hvs() -> np.ndarray:
    return np.random.default_rng(1).choice([-1, 1], size=(4, 64))


# the sum over units, per sample, of a program that only shifts input 0
def shifted(evaluator: Evaluator, k: int) -> np.ndarray:
    hvs, _ = evaluator.encode(genome("input_0", k, "hv_shift_units"))
    assert hvs is not None
    return hvs


# Tests


def test_units_in_order_score_the_same_as_their_connections() -> None:
    """connections from each unit to the next give the same hvs, cost,
    fingerprint and largest int as units in order, for shifts inside and past
    the samples, also for the samples that evolution does not see.

    fails if the fewest steps are counted wrong, if the direction of a
    connection is flipped, if a group gets the steps of other samples, or if
    the shift costs something when each unit has one unit after it.
    """
    a, b, lengths = samples_of_many_lengths()
    samples = np.array([0, 2, 3, 5])

    def evaluator(edges: list[Any] | None) -> Evaluator:
        return Evaluator(
            [a, b],
            np.zeros(len(lengths)),
            samples,
            folds=2,
            seed=0,
            unit_ops=True,
            lengths=lengths,
            edges=edges,
        )

    ordered, connected = evaluator(None), evaluator(in_order(lengths))
    assert connected.largest_int == ordered.largest_int
    for k in (0, 1, 2, 6, 7, 20):
        for program in (
            genome("input_0", k, "hv_shift_units", "input_1", "hv_bind"),
            genome("input_1", k, "hv_shift_units"),
        ):
            hvs, cost = connected.encode(program)
            ordered_hvs, ordered_cost = ordered.encode(program)
            assert hvs is not None
            assert ordered_hvs is not None
            assert np.array_equal(hvs, ordered_hvs)
            assert cost == ordered_cost
            assert connected.fingerprint(program) == ordered.fingerprint(
                program
            )


def test_numbering_the_units_another_way_changes_nothing() -> None:
    """giving the units of each graph other numbers, with the labels and the
    connections moved the same way, gives the same hvs and fingerprints for
    random programs.

    fails if any op on samples with connections reads the order of the units,
    for example if `hv_keep_units` is still there, or if the probes shift
    units in order.
    """
    rng = np.random.default_rng(0)
    labels, lengths, edges = random_graphs(rng, 12)
    moved_labels = np.zeros_like(labels)
    moved_edges: list[Any] = []
    for i, length in enumerate(lengths):
        # unit u becomes unit new[u]
        new = rng.permutation(length)
        moved_labels[i, new] = labels[i, :length]
        moved_edges.append(new[edges[i]])
    first = evaluator_on(
        Lookup(label_hvs(), labels),
        unit_ops=True,
        lengths=lengths,
        edges=edges,
    )
    moved = evaluator_on(
        Lookup(label_hvs(), moved_labels),
        unit_ops=True,
        lengths=lengths,
        edges=moved_edges,
    )
    spawner = first.spawner()
    for _ in range(200):
        program = spawner.spawn_genome((5, 30), rng=rng)
        hvs, _ = first.encode(program)
        moved_hvs, _ = moved.encode(program)
        assert (hvs is None) == (moved_hvs is None)
        if hvs is not None and moved_hvs is not None:
            assert np.array_equal(hvs, moved_hvs)
        assert first.fingerprint(program) == moved.fingerprint(program)


def test_a_shift_sums_each_unit_once_at_its_fewest_steps() -> None:
    """on a ring of 4 units with a tail, the shift by k gives each unit the
    sum of the units whose fewest steps from it are exactly k. each unit has
    its own hv here, so the sum over units counts, for each unit, how many
    units are k steps from it. the shift adds hvs here, so it costs 1.

    fails if the shift counts every way of k steps, which brings a unit back
    to itself in 2 steps and counts the unit across the ring twice, or if it
    costs nothing.
    """
    # the ring is 0, 1, 2, 3 and back to 0, and the tail is 3 to 4
    edges = [both_ways([(0, 1), (1, 2), (2, 3), (3, 0), (3, 4)])]
    graph = evaluator_on(
        Lookup(np.eye(5, dtype=int), np.arange(5)[None]),
        unit_ops=True,
        edges=edges,
    )
    expected = {
        0: [1, 1, 1, 1, 1],
        1: [2, 2, 2, 3, 1],
        2: [2, 1, 2, 1, 2],
        3: [0, 1, 0, 0, 1],
        4: [0, 0, 0, 0, 0],
    }
    for k, counts in expected.items():
        assert shifted(graph, k).tolist() == [counts]
    _, cost = graph.encode(genome("input_0", 1, "hv_shift_units"))
    assert cost == 1


def test_the_shift_costs_only_when_a_seen_unit_adds() -> None:
    """on one-way connections, a unit with two units one step after it makes
    the shift cost 1, and a unit with two units one step before it does not.
    a unit that adds only in a sample that evolution does not see costs
    nothing, so test samples cannot change what evolution prefers.

    fails if the cost reads the units before each unit in place of the units
    after it, or if it reads the samples that evolution does not see.
    """
    units = np.ones((2, 3, 4))
    fan_out, fan_in = [[0, 1], [0, 2]], [[1, 0], [2, 0]]

    def cost(edges: list[Any]) -> int:
        evaluator = Evaluator(
            [units],
            np.zeros(2),
            np.array([0]),
            folds=2,
            seed=0,
            unit_ops=True,
            edges=edges,
        )
        _, cost = evaluator.encode(genome("input_0", 1, "hv_shift_units"))
        return cost

    assert cost([fan_out, fan_in]) == 1
    assert cost([fan_in, fan_in]) == 0
    assert cost([fan_in, fan_out]) == 0


def test_each_graph_encodes_as_if_alone() -> None:
    """with graphs of many sizes together, some that evolution does not see,
    each graph gets the hv that it gets alone.

    fails if a group of graphs of one size gets the connections of other
    graphs, for example in the order of all samples in place of the order
    of the group, or if the graphs that evolution does not see get the
    connections of the ones it sees.
    """
    rng = np.random.default_rng(0)
    labels, lengths, edges = random_graphs(rng, 20)
    # a graph of one unit with no connections, given as an empty list
    lengths[0], labels[0], edges[0] = 1, 0, []
    together = Evaluator(
        [Lookup(label_hvs(), labels)],
        np.zeros(len(lengths)),
        np.arange(0, 20, 2),
        folds=2,
        seed=0,
        unit_ops=True,
        lengths=lengths,
        edges=edges,
    )
    programs = (
        genome("input_0", 1, "hv_shift_units", "input_0", "hv_bind"),
        genome("input_0", 2, "hv_shift_units", 1, "hv_shift_units"),
    )
    for program in programs:
        hvs, _ = together.encode(program)
        assert hvs is not None
        for i, length in enumerate(lengths):
            alone = evaluator_on(
                Lookup(label_hvs(), labels[i : i + 1, :length]),
                unit_ops=True,
                edges=[edges[i]],
            )
            alone_hvs, _ = alone.encode(program)
            assert alone_hvs is not None
            assert np.array_equal(hvs[i], alone_hvs[0])


def test_units_that_cannot_reach_each_other_never_add() -> None:
    """in a graph of two parts, a shift never adds a unit of the other part,
    whatever the number of steps.

    fails if units that cannot reach each other are marked with a number of
    steps that some shift can ask for.
    """
    edges = [both_ways([(0, 1), (2, 3)])]
    graph = evaluator_on(
        Lookup(np.eye(4, dtype=int), np.arange(4)[None]),
        unit_ops=True,
        edges=edges,
    )
    assert shifted(graph, 1).tolist() == [[1, 1, 1, 1]]
    for k in (2, 3, 4, 126, 127, 128, 1000):
        assert not shifted(graph, k).any()


def test_ints_and_probes_follow_how_far_graphs_reach() -> None:
    """when the graph with the most units is not the one that reaches
    farthest, new ints still stop at the most steps a shift can take, and the
    probes still include the graph where the longest shift gives something.

    fails if the ints or the probes come from the number of units in place of
    how far a graph reaches.
    """
    # many stars of 20 units, where each unit is at most 2 steps from any
    # other, and one line of 10 units that ends 9 steps from its start
    count = 400
    lengths = np.full(count, 20)
    edges = [both_ways([(0, leaf) for leaf in range(1, 20)])] * count
    # with this seed the shuffle of the samples leaves the line out of the
    # first probes, so the probes hold it only because they follow reach
    line = 7
    lengths[line] = 10
    edges[line] = both_ways([(u, u + 1) for u in range(9)])
    graphs = evaluator_on(
        Lookup(np.eye(20, dtype=int), np.tile(np.arange(20), (count, 1))),
        unit_ops=True,
        lengths=lengths,
        edges=edges,
    )
    assert graphs.largest_int == 9
    draw = graphs.spawner().erc_generators[0]
    rng = np.random.default_rng(0)
    assert max(draw(rng) for _ in range(2000)) == 9
    # only the line gives something for a shift by 9, and nothing gives
    # anything for a shift by 50
    longest = graphs.fingerprint(genome("input_0", 9, "hv_shift_units"))
    nothing = graphs.fingerprint(genome("input_0", 50, "hv_shift_units"))
    assert longest != nothing


def test_sums_of_many_units_clip_and_do_not_wrap_around() -> None:
    """the center of a star of 130 leaves gets a sum past the int8 range, and
    the sum clips to 127 and -127 the way a bundle clips.

    fails if the sums are made in int8, which wraps around.
    """
    edges = [both_ways([(0, leaf) for leaf in range(1, 131)])]
    star = evaluator_on(
        Lookup(np.array([[1, -1]]), np.zeros((1, 131), dtype=int)),
        unit_ops=True,
        edges=edges,
    )
    # the center adds up to 127 and each leaf gets the center's 1
    assert shifted(star, 1).tolist() == [[127 + 130, -127 - 130]]


def test_edges_that_do_not_fit_raise_an_error() -> None:
    """connections to a unit past a sample's length, below 0, not given as
    pairs of whole numbers, or not given for each sample raise an error, and
    so do connections without the unit ops.

    fails if any of these checks is missing.
    """
    units = np.ones((1, 3, 4))
    for edges in (
        [[[0, 3]]],
        [[[-1, 0]]],
        [[[0, 1, 2]]],
        [[[0.5, 1]]],
        [[[0, 1]], [[1, 0]]],
    ):
        with pytest.raises(ValueError, match="edges"):
            evaluator_on(units, unit_ops=True, edges=edges)
    with pytest.raises(ValueError, match="unit_ops"):
        evaluator_on(units, edges=[[[0, 1]]])
