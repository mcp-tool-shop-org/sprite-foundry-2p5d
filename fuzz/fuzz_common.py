"""Shared plumbing for the Atheris harnesses in ``fuzz/``.

Every harness is split in two so the same property code runs everywhere:

* ``check_<target>(data: bytes) -> None`` is pure Python. It raises
  ``AssertionError`` when a property is violated and lets any unexpected
  exception escape. ``tests/test_fuzz_harnesses.py`` drives it with the seed
  corpus (and deterministic random inputs) on every platform, with no Atheris
  installed.
* ``TestOneInput(data)`` wraps the check for libFuzzer, and ``main()`` hands it
  to ``atheris.Fuzz()``. Atheris ships Linux wheels only, so on Windows/macOS
  the import is guarded and ``main()`` prints a clear message instead of
  failing to import.

Run one harness (Linux, Python 3.12+; see ``requirements/fuzz.txt``)::

    python fuzz/fuzz_nvs.py -atheris_runs=100000 fuzz/corpus/nvs
"""

from __future__ import annotations

import atexit
import contextlib
import logging
import os
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, TypeVar

ROOT = Path(__file__).resolve().parent.parent
FUZZ_DIR = Path(__file__).resolve().parent

# Fuzz the checked-out source tree, not whatever happens to be installed.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:  # Atheris ships Linux wheels only; stay importable everywhere else.
    import atheris
except ImportError:  # pragma: no cover - exercised on Windows / macOS
    atheris = None  # type: ignore[assignment]

T = TypeVar("T")


def instrument(enabled: bool) -> contextlib.AbstractContextManager[Any]:
    """Coverage-instrument repo modules, but only when fuzzing under Atheris."""
    if enabled and atheris is not None:
        return atheris.instrument_imports(include=["config", "nvs", "build2p5d", "pipeline"])
    return contextlib.nullcontext()


def main(test_one_input: Any) -> int:
    """Entry point shared by every harness (``sys.exit(main(TestOneInput))``)."""
    if atheris is None:
        print(
            "atheris is not installed (it ships Linux wheels only). Install it "
            "with `pip install --require-hashes -r requirements/fuzz.txt` on "
            "Linux, or run the property code without a fuzzer via "
            "`pytest tests/test_fuzz_harnesses.py`.",
            file=sys.stderr,
        )
        return 2
    logging.disable(logging.CRITICAL)

    executions = 0

    def counted(data: bytes) -> None:
        nonlocal executions
        executions += 1
        test_one_input(data)

    atexit.register(lambda: print(f"sf-fuzz: executions={executions}", file=sys.stderr))
    atheris.Setup(sys.argv, counted)
    atheris.Fuzz()
    return 0


class Provider:
    """Tiny, deterministic byte-stream consumer (subset of FuzzedDataProvider).

    Used instead of ``atheris.FuzzedDataProvider`` so a corpus seed means
    exactly the same thing under Atheris and in the plain-pytest corpus tests.
    Running out of data degrades cleanly to neutral values so short inputs stay
    valid and libFuzzer can minimise freely.
    """

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0

    def remaining(self) -> int:
        return len(self._data) - self._pos

    def bytes(self, n: int) -> bytes:
        chunk = self._data[self._pos : self._pos + n]
        self._pos += len(chunk)
        return chunk

    def rest(self) -> bytes:
        return self.bytes(self.remaining())

    def int_in_range(self, lo: int, hi: int) -> int:
        span = hi - lo + 1
        nbytes = max(1, (span.bit_length() + 7) // 8)
        raw = int.from_bytes(self.bytes(nbytes), "little")
        return lo + raw % span

    def float_in_range(self, lo: float, hi: float) -> float:
        u = self.int_in_range(0, 65535) / 65535.0
        return lo + (hi - lo) * u

    def bool(self) -> bool:
        return self.int_in_range(0, 1) == 1

    def pick(self, seq: Sequence[T]) -> T:
        return seq[self.int_in_range(0, len(seq) - 1)]

    def text(self, max_len: int = 40) -> str:
        """A short UTF-8 string; invalid byte sequences are replaced."""
        n = self.int_in_range(0, max_len)
        return self.bytes(n * 4).decode("utf-8", errors="replace")[:n]


_SCRATCH: Path | None = None


def scratch_dir() -> Path:
    """One temp directory per process, removed at exit."""
    global _SCRATCH
    if _SCRATCH is None:
        import shutil
        import tempfile

        _SCRATCH = Path(tempfile.mkdtemp(prefix="sf-fuzz-")).resolve()
        atexit.register(shutil.rmtree, _SCRATCH, ignore_errors=True)
    return _SCRATCH


@contextlib.contextmanager
def patched_environ(updates: dict[str, str | None]) -> Iterator[None]:
    """Temporarily overlay ``os.environ`` (restored even if the check raises)."""
    saved = {k: os.environ.get(k) for k in updates}
    try:
        for key, val in updates.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val
        yield
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
