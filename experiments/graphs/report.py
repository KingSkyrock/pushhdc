"""Writes the baselines and an evolved encoder to `results/<dataset>.txt`.

Run with `uv run --with grakel python -m experiments.graphs.report mutag`, or
`nci1`, `enzymes`, `bzr` or `cox2` in place of `mutag`.
"""

import sys

from experiments.graphs import baselines, evolve
from experiments.protocol import write_report


def main() -> None:
    name = sys.argv[1]
    write_report(
        name,
        lambda: baselines.main(name),
        lambda: evolve.main(name),
        evolve.DIMENSION,
    )


if __name__ == "__main__":
    main()
