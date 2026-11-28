"""A live world: created once at its Big Bang, then stepped in real time for as long as it lives.

Everything about a world lives in one folder, `<home>/<name>/`:
- `seed.json`: the seed and every setting, written at the Big Bang and never changed;
- `events.jsonl`, `census.csv`: every birth, death and act of nature, and an hourly census (small, readable);
- `checkpoint.pkl.gz`: the whole world, saved every few minutes, so it resumes exactly where it paused;
- `snapshots/`: one checkpoint per world day;
- `info.json`, `now.json`, `replay/`, `graves.json`, `kills.json`: what the map page shows.

Stopping a world pauses it: no world time passes while it is not running.
"""
import csv
import dataclasses
import gzip
import json
import os
import pickle
import shutil
import signal
import sys
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import FrameType
from typing import Any

from tessera import __version__
from tessera.config import STEPS_PER_DAY, STEPS_PER_HOUR, STEPS_PER_SECOND, Params
from tessera.files import RunLock, write_atomic
from tessera.replay import EVERY as REPLAY_EVERY
from tessera.replay import Graves, Recorder
from tessera.sim import Sim
from tessera.view import named, snapshot, static_info
from tessera.weather import Place, Reading, WeatherUnavailableError, fetch
from tessera.world import clock

CHECKPOINT_EVERY = 600  # steps: every 5 minutes of world time
REAL_TIME = 1 / STEPS_PER_SECOND  # seconds per step
VIEW_EVERY_S = 0.5  # the most often a snapshot is handed to the map page (wall-clock seconds)
NOW_FILE_EVERY_S = 60.0  # the most often now.json is rewritten, so a viewer started later has a picture
WEATHER_TIMEOUT_S = 10.0

Snapshot = dict[str, Any]
Listener = Callable[[Snapshot], None]
ReadWeather = Callable[[], Reading]


@dataclass(frozen=True)
class WorldPaths:
    name: str
    folder: Path

    @property
    def seed(self) -> Path:
        return self.folder / "seed.json"

    @property
    def checkpoint(self) -> Path:
        return self.folder / "checkpoint.pkl.gz"

    @property
    def ended(self) -> Path:
        return self.folder / "ENDED"

    @property
    def now(self) -> Path:
        return self.folder / "now.json"

    @property
    def info(self) -> Path:
        return self.folder / "info.json"

    @property
    def events(self) -> Path:
        return self.folder / "events.jsonl"

    @property
    def census(self) -> Path:
        return self.folder / "census.csv"


def paths_for(home: Path, name: str) -> WorldPaths:
    if not name or any(c in name for c in '/\\:*?"<>|') or name in (".", ".."):
        raise ValueError(f"not a usable world name: {name!r} (letters, digits, - and _ work everywhere)")
    return WorldPaths(name, home / name)


def default_home() -> Path:
    """Where worlds live unless --home or TESSERA_HOME says otherwise."""
    env = os.environ.get("TESSERA_HOME")
    return Path(env).expanduser() if env else Path.home() / "tessera-worlds"


def write_json(path: Path, data: object) -> None:
    write_atomic(path, json.dumps(data, separators=(",", ":")).encode())


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def save(sim: Sim, path: Path) -> None:
    write_atomic(path, gzip.compress(pickle.dumps(sim, protocol=pickle.HIGHEST_PROTOCOL), compresslevel=6))


def load(path: Path) -> Sim:
    """Only open checkpoints you made yourself: a pickle can run code when it is loaded."""
    with gzip.open(path, "rb") as f:
        sim = pickle.load(f)  # noqa: S301 - the world's own checkpoint, written by save() above
    if not isinstance(sim, Sim):
        raise TypeError(f"{path} does not hold a world")
    return sim


def _jsonable(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, tuple):
        return list(value)
    return value


def append_events(paths: WorldPaths, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    with open(paths.events, "a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, sort_keys=True) + "\n")


def append_census(paths: WorldPaths, rows: list[dict[str, float]]) -> None:
    if not rows:
        return
    new = not paths.census.exists()
    with open(paths.census, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)


def note(sim: Sim, kind: str, **fields: Any) -> dict[str, Any]:
    return {"step": sim.step_no, "time": clock(sim.params, sim.step_no).isoformat(timespec="seconds"), "kind": kind,
            **fields}


def settings(paths: WorldPaths) -> dict[str, Any]:
    data = read_json(paths.seed)
    if not isinstance(data, dict):
        raise FileNotFoundError(f"no world called {paths.name} in {paths.folder.parent} (make one with `tessera new`)")
    return data


def place_of(paths: WorldPaths) -> Place | None:
    """The place a world takes its rain from, or None for made-up weather."""
    raw = settings(paths).get("weather")
    return Place(float(raw["lat"]), float(raw["lon"]), str(raw["label"])) if raw else None


def weather_for(paths: WorldPaths) -> ReadWeather | None:
    """How a world reads its rain: from its place's real weather, or None when it makes its own."""
    place = place_of(paths)
    if place is None:
        return None
    return lambda: fetch(place, WEATHER_TIMEOUT_S)


def create(paths: WorldPaths, seed: int, params: Params, place: Place | None) -> Sim:
    """The Big Bang. Refuses to overwrite a world that already exists."""
    if paths.folder.exists():
        raise FileExistsError(f"world {paths.name} already exists in {paths.folder}; pick another name")
    sim = Sim(params, seed, None)
    paths.folder.mkdir(parents=True)
    seed_info = {"name": paths.name, "seed": seed, "big_bang": params.start.isoformat(timespec="seconds"),
                 "version": __version__,
                 "weather": dataclasses.asdict(place) if place else None,
                 "params": {k: _jsonable(v) for k, v in dataclasses.asdict(params).items()}}
    paths.seed.write_text(json.dumps(seed_info, indent=2) + "\n", encoding="utf-8")
    append_events(paths, [note(sim, "big bang", founders=sim.alive(), seed=seed, version=__version__)])
    save(sim, paths.checkpoint)
    write_json(paths.info, static_info(sim, paths.name))
    return sim


class Runner:
    """Steps one world until everyone has died, it is told to stop, or a step limit is reached.

    seconds_per_step 0 runs as fast as the computer allows. read_weather None: the world makes up its own rain.
    Listeners (the map page) get a snapshot at most twice a wall-clock second; the world never waits for them.
    """

    def __init__(self, paths: WorldPaths, seconds_per_step: float, read_weather: ReadWeather | None,
                 listeners: list[Listener]) -> None:
        if paths.ended.exists():
            raise RuntimeError(f"world {paths.name} has ended ({paths.ended}); a world can't be brought back")
        self.paths = paths
        self.read_weather = read_weather
        self.place = place_of(paths)
        self.seconds_per_step = seconds_per_step
        self.listeners = listeners
        self.sim = load(paths.checkpoint)
        self.pending: list[dict[str, Any]] = [note(self.sim, "resumed", version=__version__)]
        self.recent: deque[dict[str, Any]] = deque(self.pending, maxlen=60)  # the latest events, for viewers
        self.stopping = False
        self.sky: dict[str, Any] | None = None
        self.recorder = Recorder(paths.folder / "replay")
        self.graves = Graves(paths.folder / "graves.json")
        self.kills: dict[str, int] = read_json(paths.folder / "kills.json") or {}
        self.positions: dict[int, tuple[int, int]] = {}
        self.viewed_at = 0.0
        self.now_written_at = 0.0
        write_json(paths.info, static_info(self.sim, paths.name))

    def stop(self, signum: int, frame: FrameType | None) -> None:
        self.stopping = True

    def _weather(self) -> None:
        if self.read_weather is None:
            return  # made-up weather: the world rolls its own rain (Params.synthetic_weather)
        try:
            reading = self.read_weather()
        except WeatherUnavailableError as error:
            print(f"step {self.sim.step_no}: weather unavailable, keeping the last ({error})", file=sys.stderr)
            self._note("weather missing", error=str(error))
            return
        self.sim.ground.raining = reading.raining
        self.sky = {**dataclasses.asdict(reading), "place": self.place.label if self.place else ""}
        self._note("weather", reading=dataclasses.asdict(reading))

    def _drain(self) -> None:
        """Moves the world's own births and deaths into the log queue, keeping everything in step order."""
        sim = self.sim
        for event in sim.events:
            when = clock(sim.params, event.step).isoformat(timespec="seconds")
            entry = {"step": event.step, "time": when, "kind": event.kind, "ident": event.ident,
                     "other": event.other, "detail": event.detail}
            if event.kind == "death" and event.detail.startswith("killed by "):
                killer = event.detail.removeprefix("killed by ")
                self.kills[killer] = self.kills.get(killer, 0) + 1
            self.pending.append(entry)
            self.recent.append(entry)
        sim.events.clear()

    def _note(self, kind: str, **fields: Any) -> None:
        self._drain()
        entry = note(self.sim, kind, **fields)
        self.pending.append(entry)
        self.recent.append(entry)

    def snapshot(self) -> Snapshot:
        self._drain()
        return snapshot(self.sim, self.paths.name, list(self.recent), self.sky)

    def _housekeeping_failed(self, what: str, error: OSError) -> None:
        """Replay samples, graves and the map's files are for viewers: a failed write is noted, never fatal."""
        print(f"step {self.sim.step_no}: could not write {what} ({error}); the world carries on", file=sys.stderr)

    def _record(self) -> None:
        """Every 10 world seconds: a replay sample and the graves, whether or not anyone is watching."""
        now = self.snapshot()
        try:
            self.recorder.add(now)
        except OSError as error:
            self._housekeeping_failed("a replay sample", error)
        self.graves.update(self.positions, now)
        self.positions = {c["id"]: (c["x"], c["y"]) for c in now["creatures"]}
        wall = time.monotonic()
        if self.listeners and wall - self.viewed_at >= VIEW_EVERY_S:
            self.viewed_at = wall
            for listener in self.listeners:
                listener(now)
        if wall - self.now_written_at >= NOW_FILE_EVERY_S:
            self.now_written_at = wall
            try:
                write_json(self.paths.now, now)
            except OSError as error:
                self._housekeeping_failed("now.json", error)

    def _flush(self) -> None:
        self._drain()
        append_events(self.paths, self.pending)
        self.pending = []
        append_census(self.paths, self.sim.census)
        self.sim.census.clear()

    def checkpoint(self) -> None:
        """Logs first, then the state. A crash in between replays at most 5 minutes after the "resumed" event,
        so those few log lines can appear twice (with the same steps)."""
        self._flush()
        save(self.sim, self.paths.checkpoint)
        try:
            self.graves.save()
            write_json(self.paths.folder / "kills.json", self.kills)
        except OSError as error:
            self._housekeeping_failed("graves or kills", error)

    def _daily_snapshot(self) -> None:
        day = self.sim.step_no // STEPS_PER_DAY
        target = self.paths.folder / "snapshots" / f"day-{day:05d}.pkl.gz"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.paths.checkpoint, target)

    def _finish(self, kind: str) -> None:
        self._note(kind)
        self.checkpoint()
        now = self.snapshot()
        now["recent"] = [named(e) for e in self.recent]
        write_json(self.paths.now, now)
        for listener in self.listeners:
            listener(now)

    def run(self, max_steps: int | None) -> None:
        """Holds the world's lock while it runs, so a second `tessera run` of the same world is refused."""
        with RunLock(self.paths.folder, self.paths.name):
            for stray in self.paths.folder.glob("*.tmp"):
                stray.unlink(missing_ok=True)  # left by a crash mid-write; nobody else can be writing now
            self.sim = load(self.paths.checkpoint)  # the latest state, now that nobody else can be writing it
            self._run(max_steps)

    def _run(self, max_steps: int | None) -> None:
        sim = self.sim
        self._weather()  # a fresh reading on every start
        done = 0
        next_at = time.monotonic()
        while not self.stopping and (max_steps is None or done < max_steps):
            if sim.step_no % STEPS_PER_HOUR == 0 and done:
                self._weather()
            sim.step()
            done += 1
            if sim.alive() == 0:
                self._finish("world ended")
                self.paths.ended.write_text(clock(sim.params, sim.step_no).isoformat(timespec="seconds") + "\n")
                return
            if sim.step_no % REPLAY_EVERY == 0:
                self._record()
            if sim.step_no % CHECKPOINT_EVERY == 0:
                self.checkpoint()
            if sim.step_no % STEPS_PER_DAY == 0:
                self._daily_snapshot()
            if self.seconds_per_step > 0:
                next_at += self.seconds_per_step
                delay = next_at - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                elif delay < -5.0:
                    next_at = time.monotonic()  # fell far behind (sleep, heavy load): carry on, don't race
        self._finish("paused")


Handlers = list[tuple[int, Any]]


def install_signal_handlers(runner: Runner) -> Handlers:
    """Ctrl-C (and a service manager's stop) pause the world cleanly instead of killing it mid-step. Returns the
    handlers it replaced, for restore_signal_handlers."""
    replaced: Handlers = []
    for name in ("SIGINT", "SIGTERM"):
        if hasattr(signal, name):
            number = getattr(signal, name)
            replaced.append((number, signal.signal(number, runner.stop)))
    return replaced


def restore_signal_handlers(replaced: Handlers) -> None:
    for number, handler in replaced:
        signal.signal(number, handler)
