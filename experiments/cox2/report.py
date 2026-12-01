"""Writes COX2 baseline results to `experiments/cox2/results/cox2.txt` (or a custom path)."""

import argparse
import io
from contextlib import redirect_stdout
from pathlib import Path

from experiments.cox2 import baselines

DEFAULT_OUT_PATH = Path(__file__).parent / "results" / "cox2.txt"


def main(out_path: Path = DEFAULT_OUT_PATH) -> None:
    buf = io.StringIO()
    with redirect_stdout(buf):
        baselines.main()
    text = buf.getvalue()
    print(text, end="")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "out_path",
        nargs="?",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Optional output file path",
    )
    args = parser.parse_args()
    main(args.out_path)
