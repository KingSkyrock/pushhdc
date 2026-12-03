"""Anneals an encoder for UCI HAR from the raw sensor signals, and reports its
test accuracy. This is `evolve.py` with simulated annealing as the search, on
the same inputs, evaluator and protocol.

Run with `uv run python -m experiments.human_activity_recognition.annealing`.
"""

from experiments.human_activity_recognition.common import SEED, problem
from experiments.protocol import anneal_and_report


def main() -> None:
    print(anneal_and_report(**problem(), seed=SEED))


if __name__ == "__main__":
    main()
