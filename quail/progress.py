import contextlib
import logging
import os
import sys
import time

from rich.console import Console
from rich.markup import escape
from rich.progress import (
    BarColumn,
    ProgressColumn,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
)
from rich.progress import Progress as Bar
from rich.text import Text

_GPU_INDEX = None
LOG_TAG_ENV = "QUAIL_LOG_TAG"


def set_gpu_index(index: int | None) -> None:
    global _GPU_INDEX
    _GPU_INDEX = index


class _GpuFilter(logging.Filter):
    def filter(self, record):
        tag = os.environ.get(LOG_TAG_ENV)
        record.gpu = (("" if not tag else f"[{tag}]")
                      + ("" if _GPU_INDEX is None else f"[GPU {_GPU_INDEX}]"))
        return True


_CONSOLES: dict = {}


def console() -> Console:
    found = _CONSOLES.get(id(sys.stdout))
    if found is None or found.file is not sys.stdout:
        _CONSOLES.clear()
        found = _CONSOLES[id(sys.stdout)] = Console(file=sys.stdout, highlight=False)
    return found


class _ConsoleHandler(logging.Handler):
    def emit(self, record):
        found = console()
        tag, text = getattr(record, "gpu", ""), self.format(record)
        if not found.is_terminal:
            stamp = time.strftime("%m-%d %H:%M:%S", time.localtime(record.created))
            line = f"{record.levelname} {stamp} [quail]{tag} {text}"
            encoding = getattr(found.file, "encoding", None) or "utf-8"
            print(line.encode(encoding, "replace").decode(encoding),
                  file=found.file, flush=True)
        elif not getattr(record, "detail", False):
            done = getattr(record, "done", False)
            mark = "[green]✓[/green]" if done else "[dim]·[/dim]"
            found.print(f"  {mark} [dim]{escape(tag)}[/dim]{escape(text.strip())}",
                        soft_wrap=True)


class _CountColumn(ProgressColumn):
    def render(self, task):
        return Text(f"{int(task.completed):,} of {int(task.total):,} "
                    f"{task.fields['unit']}")


class _RateColumn(ProgressColumn):
    def render(self, task):
        if task.speed is None:
            return Text("")
        return Text(f"{task.speed:,.0f} {task.fields['unit']}/s", style="bold")


def _clock(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes}:{seconds:02d}"


class _TimeColumn(ProgressColumn):
    def render(self, task):
        text = f"{_clock(task.elapsed or 0)} elapsed"
        if task.time_remaining is not None:
            text += f", {_clock(task.time_remaining)} left"
        return Text(text, style="dim")


logger = logging.getLogger("quail")
if not logger.handlers:
    logger.addHandler(_ConsoleHandler())
    logger.addFilter(_GpuFilter())
    logger.setLevel(logging.INFO)
    logger.propagate = False

_QUIET = 0
_SINK = None
_ANSWER_SINK = None


def set_progress_sink(sink, *, owner=None) -> None:
    global _SINK
    if owner is None or _SINK is owner:
        _SINK = sink


def set_answer_sink(sink, *, owner=None) -> None:
    global _ANSWER_SINK
    if owner is None or _ANSWER_SINK is owner:
        _ANSWER_SINK = sink


def answer_sink():
    return _ANSWER_SINK


def progress_sink():
    return _SINK


def say(message: str, *, done: bool = False) -> None:
    if not _QUIET:
        logger.info(message, extra={"done": done})


def detail(message: str) -> None:
    if not _QUIET:
        logger.info(message, extra={"detail": True})


@contextlib.contextmanager
def quiet():
    global _QUIET
    _QUIET += 1
    try:
        yield
    finally:
        _QUIET -= 1


class Progress:
    def __init__(self, label: str, total: int | None = None,
                 unit: str = "documents", every: float = 5.0, *, emit=say):
        self.label = label
        self.total = total
        self.unit = unit
        self.every = every
        self.emit = emit
        self.done = 0
        self.started = time.perf_counter()
        self._last = self.started
        self._logged = 0
        self._bar = self._task = None
        if emit is say and not _QUIET and total and console().is_terminal:
            self._bar = Bar(
                TextColumn(" "), SpinnerColumn(), TextColumn("{task.description}"),
                BarColumn(complete_style="green", finished_style="green"),
                _CountColumn(), TaskProgressColumn("{task.percentage:>3.0f}%"),
                _RateColumn(), _TimeColumn(), console=console(), transient=True)
            self._task = self._bar.add_task(label, total=total, unit=unit)
            self._bar.start()

    def update(self, done: int) -> None:
        if self._bar is not None:
            self._bar.advance(self._task, done - self.done)
        self.done = done
        now = time.perf_counter()
        if now - self._last < self.every:
            return
        self._last = now
        self._report()
        step = (self.total or 0) / 10
        if self._bar is None and done - self._logged >= step:
            self._logged = done
            self.emit(self._line(self.label, now))

    def finish(self, label: str, extra: str = "") -> None:
        if self._bar is not None:
            self._bar.stop()
            self._bar = None
        line = self._line(label, time.perf_counter())
        line = f"{line}, {extra}" if extra else line
        if self.emit is say:
            say(line, done=True)
        else:
            self.emit(line)
        self._report()

    def _report(self) -> None:
        if _SINK is not None:
            _SINK(self.label, self.done, self.total, self.unit)

    def _line(self, label: str, now: float) -> str:
        elapsed = now - self.started
        rate = self.done / elapsed if elapsed > 0 else 0.0
        count = f"{self.done:,}"
        if self.total is not None:
            count += f" of {self.total:,}"
        return (f"{label}: {count} {self.unit} in {elapsed:.1f} s "
                f"({rate:,.0f} per second)")
