"""A progress bar for the long runs of the experiments.

`RunBar` is a `pushhdc.fitness.Progress`: pass it as `progress` to
`evolve_and_report` or `anneal_and_report`, and it draws the stage of the run
(annealing or evolving, simplifying, choosing, tuning ints, reporting) with a
bar for the stages that count steps. in a terminal one line gets redrawn each
second, so the clocks keep running while a stage with no count goes on. when
the output is not a terminal, such as a log file, it writes a line each time
the stage or the count changes instead.
"""

import shutil
import sys
import threading
import time
from typing import TextIO

BAR_WIDTH = 24


def clock(seconds: float) -> str:
    """seconds as h:mm:ss."""
    seconds = max(0, round(seconds))
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def bar(done: int, total: int, width: int = BAR_WIDTH) -> str:
    """a bar of `width` cells, as full as `done` is of `total`."""
    filled = 0 if total <= 0 else min(width, width * done // total)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


class RunBar:
    """shows the progress of a list of runs, one at a time. call `start` at
    the start of each run, pass the object to the run as its `progress`, and
    call `finish` with a line about the result at the end of each run."""

    def __init__(self, total_runs: int, stream: TextIO | None = None) -> None:
        self.total_runs = total_runs
        self.stream = stream or sys.stderr
        self.live = self.stream.isatty()
        self._lock = threading.Lock()
        self._began = time.perf_counter()
        self._durations: list[float] = []
        self._run = 0
        self._active = False
        self._name = ""
        self._run_began = self._began
        self._stage = ""
        self._stage_began = self._began
        self._done = 0
        self._total = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if self.live:
            self._thread = threading.Thread(target=self._redraw, daemon=True)
            self._thread.start()

    def start(self, name: str) -> None:
        """starts the next run, with `name` for its line."""
        with self._lock:
            now = time.perf_counter()
            self._run += 1
            self._active = True
            self._name = name
            self._run_began = now
            self._stage = "starting"
            self._stage_began = now
            self._done = self._total = 0
            self._draw(changed=True)

    def __call__(self, stage: str, done: int, total: int) -> None:
        with self._lock:
            if stage != self._stage:
                self._stage_began = time.perf_counter()
            self._stage, self._done, self._total = stage, done, total
            self._draw(changed=True)

    def finish(self, message: str) -> None:
        """ends the run and prints `message` under the finished runs."""
        with self._lock:
            self._durations.append(time.perf_counter() - self._run_began)
            self._active = False
            self._clear()
            self.stream.write(message + "\n")
            self.stream.flush()

    def close(self) -> None:
        """stops redrawing."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        with self._lock:
            self._clear()

    def line(self) -> str:
        """the line that the bar shows now."""
        now = time.perf_counter()
        stage_time = now - self._stage_began
        run_time = now - self._run_began
        if self._total > 0:
            share = 100 * self._done // self._total
            count = (
                f"{bar(self._done, self._total)} "
                f"{self._done}/{self._total} {share}%"
            )
            rate = stage_time / self._done if self._done else 0
            left = rate * (self._total - self._done)
            stage = f"{self._stage} {count} {clock(stage_time)}"
            if self._done:
                stage += f" (~{clock(left)} left)"
        else:
            stage = f"{self._stage} {clock(stage_time)}"
        parts = [
            f"[run {self._run}/{self.total_runs}] {self._name}",
            stage,
            f"run {clock(run_time)}",
            f"total {clock(now - self._began)}",
        ]
        if self._durations:
            average = sum(self._durations) / len(self._durations)
            remaining = self.total_runs - self._run
            left = average * remaining + max(0, average - run_time)
            parts.append(f"~{clock(left)} to finish")
        return " | ".join(parts)

    # a terminal gets one line that is drawn over again. anything else gets a
    # new line for each change
    def _draw(self, *, changed: bool) -> None:
        if self.live:
            width = shutil.get_terminal_size().columns - 1
            self.stream.write("\r" + self.line()[:width].ljust(width))
        elif changed:
            self.stream.write(self.line() + "\n")
        self.stream.flush()

    def _clear(self) -> None:
        if self.live:
            width = shutil.get_terminal_size().columns - 1
            self.stream.write("\r" + " " * width + "\r")

    def _redraw(self) -> None:
        while not self._stop.wait(1.0):
            with self._lock:
                if self._active:
                    self._draw(changed=False)
