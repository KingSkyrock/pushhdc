"""Evolves an encoder for UCI HAR from the raw sensor signals, and reports its
test accuracy.

Run with `uv run python -m experiments.human_activity_recognition.evolve`.
"""

from experiments.human_activity_recognition.common import SEED, problem
from experiments.protocol import evolve_and_report


def main() -> None:
    print(evolve_and_report(**problem(), seed=SEED))


if __name__ == "__main__":
    main()
