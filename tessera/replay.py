"""A watchable record of a live world: one compact sample every 10 seconds, kept by the viewer, plus graves.

Built from the world's own snapshots; nothing here changes the world. Samples go into one file per world hour under
`<world>/replay/` (closed hours are gzipped), so "replay the last 24 hours" is a matter of reading a few files.
Graves remember where each creature died for a world day, for the map page.
"""
import gzip
import json
from pathlib import Path
from typing import Any

from tessera.config import STEPS_PER_HOUR, STEPS_PER_SECOND
from tessera.files import replace, unlink, write_atomic

EVERY = 10 * STEPS_PER_SECOND  # steps between samples
FOOD_EVERY = 6  # samples between plant layers (a minute)
GRAVE_STEPS = 24 * STEPS_PER_HOUR  # graves stay on the map for a world day
HEADINGS = ("stay", "N", "E", "S", "W")


def flags(c: dict[str, Any]) -> int:
    return int(c["sick"]) | int(c["bit"]) << 1 | int(c["ate"]) << 2 | int(c["move"] != "stay") << 3 \
        | HEADINGS.index(c["heading"]) << 4


def sample(now: dict[str, Any], with_food: bool) -> dict[str, Any]:
    """id, x, y, flags, energy x100, age in tenths of an hour, lifespan in hours, diet x100, brain, family."""
    out: dict[str, Any] = {
        "step": now["step"], "time": now["time"], "daylight": now["daylight"], "raining": now["raining"],
        "nature": now["nature"], "fire": now["fire"], "flooded": now["flooded"], "sky": now.get("sky"),
        "c": [[c["id"], c["x"], c["y"], flags(c), round(c["energy"] * 100), round(c["age_h"] * 10),
               round(c["max_age_h"]), round(c["diet"] * 100), c["brain"], c["family"]] for c in now["creatures"]],
    }
    if with_food:
        out["food"] = [[round(v, 1) for v in row] for row in now["food"]]
    return out


class Recorder:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.count = 0
        self.last_step = -1

    def add(self, now: dict[str, Any]) -> bool:
        """Keeps a sample when the world has moved on by EVERY steps. Returns True if it kept one."""
        step = int(now["step"])
        if self.last_step >= 0 and step - self.last_step < EVERY:
            return False
        self.last_step = step
        hour = step // STEPS_PER_HOUR
        self.folder.mkdir(parents=True, exist_ok=True)
        target = self.folder / f"{hour:06d}.jsonl"
        if not target.exists():
            self._close_hours_before(hour)
        with open(target, "a", encoding="utf-8") as f:
            f.write(json.dumps(sample(now, self.count % FOOD_EVERY == 0), separators=(",", ":")) + "\n")
        self.count += 1
        return True

    def _close_hours_before(self, hour: int) -> None:
        """Gzips finished hours. The .gz appears whole (written aside, then renamed) before the plain file goes, so
        a reader never sees a half-written hour."""
        for path in self.folder.glob("*.jsonl"):
            if int(path.stem) < hour:
                packed = path.with_suffix(".jsonl.gz")
                tmp = packed.with_name(packed.name + ".tmp")
                with open(path, "rb") as src, gzip.open(tmp, "wb") as dst:
                    dst.write(src.read())
                replace(tmp, packed)
                unlink(path)


def _read_lines(path: Path) -> list[str]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return f.readlines()
    with open(path, encoding="utf-8") as f:
        return f.readlines()


def load(folder: Path, first_step: int, every: int) -> list[dict[str, Any]]:
    """Samples from first_step on, keeping every n-th (plant layers are always kept when they fall on a kept
    sample, and the nearest earlier one is added to the first)."""
    first_hour = first_step // STEPS_PER_HOUR
    hours: dict[int, Path] = {}
    for p in folder.glob("*.jsonl*"):
        if p.name.endswith((".jsonl", ".jsonl.gz")):
            hour = int(p.name.split(".")[0])
            if hour >= first_hour and (hour not in hours or p.suffix == ".gz"):
                hours[hour] = p  # the gzipped copy wins: the plain one may be on its way out
    out: list[dict[str, Any]] = []
    last_food: Any = None
    index = 0
    for hour in sorted(hours):
        try:
            lines = _read_lines(hours[hour])
        except (EOFError, OSError):
            continue  # an hour being closed right now: skipped this time, back next time
        for line in lines:
            try:
                s = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line being written right now
            if "food" in s:
                last_food = s["food"]
            if s["step"] < first_step:
                continue
            if index % every == 0:
                if not out and "food" not in s and last_food is not None:
                    s["food"] = last_food
                out.append(s)
            index += 1
    return out


class Graves:
    """Where creatures died, for a world day."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.graves: list[dict[str, Any]] = []
        if path.exists():
            try:
                self.graves = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self.graves = []

    def update(self, before: dict[int, tuple[int, int]], now: dict[str, Any]) -> None:
        deaths = {e["ident"]: e for e in now.get("recent", []) if e.get("kind") == "death"}
        alive = {c["id"] for c in now["creatures"]}
        known = {g["id"] for g in self.graves}
        for ident, (x, y) in before.items():
            if ident not in alive and ident in deaths and ident not in known:
                event = deaths[ident]
                self.graves.append({"id": ident, "x": x, "y": y, "step": event["step"], "cause": event["detail"],
                                    "name": event.get("names", {}).get(str(ident), "")})
        self.graves = [g for g in self.graves if now["step"] - g["step"] < GRAVE_STEPS]

    def save(self) -> None:
        write_atomic(self.path, json.dumps(self.graves).encode())
