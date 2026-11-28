"""Safe file handling on every OS: whole-or-nothing writes, retries for Windows, and one runner per world."""
import os
import sys
import tempfile
import time
from pathlib import Path
from types import TracebackType
from typing import IO

RETRIES = 10


def replace(source: Path, target: Path) -> None:
    """os.replace, retried briefly: on Windows a file another reader has open can't be replaced for a moment."""
    for attempt in range(RETRIES):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == RETRIES - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def unlink(path: Path) -> None:
    """Path.unlink, retried briefly for the same reason; a file that is already gone is fine."""
    for attempt in range(RETRIES):
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError:
            if attempt == RETRIES - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def write_atomic(path: Path, data: bytes) -> None:
    """Written whole or not at all, so a reader (or a crash) never sees half a file. Each write uses its own
    temporary name, so two writers can't trip over each other's."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        replace(Path(tmp), path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class WorldBusyError(RuntimeError):
    """Another `tessera run` already has this world."""


class RunLock:
    """An exclusive lock on <world>/LOCK while a world runs, so it can't be run twice at once. The operating system
    releases it if the process dies, so a crash never leaves a world locked."""

    def __init__(self, folder: Path, name: str) -> None:
        self.path = folder / "LOCK"
        self.name = name
        self.file: IO[bytes] | None = None

    def __enter__(self) -> "RunLock":
        f = open(self.path, "a+b")  # noqa: SIM115 - held open for as long as the lock
        try:
            if sys.platform == "win32":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            f.close()
            raise WorldBusyError(f"world {self.name} is already running in another tessera process") from error
        self.file = f
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None,
                 trace: TracebackType | None) -> None:
        if self.file is None:
            return
        if sys.platform == "win32":
            import msvcrt

            self.file.seek(0)
            msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
        self.file.close()
        self.file = None
