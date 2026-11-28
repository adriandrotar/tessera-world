"""The chronicle: one page per world day, built only from what the world recorded.

    tessera chronicle my-world 2026-11-23                  # print that day's facts (who was born, died, killed...)
    tessera chronicle my-world 2026-11-23 --writer CMD     # hand the facts to a writer, save the episode
    tessera chronicle my-world --catch-up --writer CMD     # every finished day that has no episode yet

The writer is any command that reads a prompt on stdin and prints the episode (a local or hosted language model,
or a script of your own). It is given only the facts below, so it can't invent events; the numbers table under
each episode is generated here, not by the writer. Episodes are Markdown files in `<world>/chronicle/`.
"""
import csv
import gzip
import json
import os
import re
import shlex
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from importlib import resources
from pathlib import Path
from typing import Any

from tessera.live import WorldPaths, read_json, settings
from tessera.view import name_of

WRITER_TIMEOUT_S = 900
EDGE = 1  # within this many tiles of the border counts as "on the edge"
DEATH_WORDS = {"starved": "starved", "thirst": "died of thirst", "old age": "died of old age",
               "illness": "died of illness", "burned": "burned", "fire": "burned", "drowned": "drowned"}

Event = dict[str, Any]
Frame = dict[str, Any]


@dataclass(frozen=True)
class World:
    name: str
    big_bang: datetime
    founders: int
    size: int
    place: str
    folder: Path

    @property
    def pages(self) -> Path:
        return self.folder / "chronicle"

    def day_number(self, day: date) -> int:
        return (day - self.big_bang.date()).days + 1

    def page(self, day: date) -> Path:
        return self.pages / f"day-{self.day_number(day):04d}.md"


def open_world(paths: WorldPaths) -> World:
    seed = settings(paths)
    place = (seed.get("weather") or {}).get("label") or "weather"
    return World(paths.name, datetime.fromisoformat(seed["big_bang"]), int(seed["params"]["founders"]),
                 int(seed["params"]["size"]), str(place), paths.folder)


def when(event: Event) -> datetime:
    return datetime.fromisoformat(event["time"])


def load_events(world: World) -> list[Event]:
    """Every event; a half-written last line (the world is running right now) is skipped."""
    out: list[Event] = []
    with (world.folder / "events.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def load_census(world: World) -> list[dict[str, Any]]:
    path = world.folder / "census.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["time"] = world.big_bang + timedelta(hours=float(row["hour"]))
    return rows


def frames_for(world: World, day: date) -> list[Frame]:
    """The replay samples (one every 10 world seconds, one file per world hour) that fall on `day`."""
    start = datetime.combine(day, datetime.min.time())
    first_hour = max(0, int((start - world.big_bang).total_seconds() // 3600) - 1)
    out: list[Frame] = []
    for hour in range(first_hour, first_hour + 27):
        for path in (world.folder / "replay" / f"{hour:06d}.jsonl.gz", world.folder / "replay" / f"{hour:06d}.jsonl"):
            if not path.exists():
                continue
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(path, "rt", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        frame = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # a line being written right now
                    if datetime.fromisoformat(frame["time"]).date() == day:
                        out.append(frame)
            break
    return out


def kill_detail(event: Event) -> int | None:
    match = re.match(r"killed by (\d+)", str(event.get("detail", "")))
    return int(match.group(1)) if match else None


def death_cause(event: Event) -> str:
    return "killed" if kill_detail(event) is not None else str(event.get("detail", "unknown"))


def father_of(event: Event) -> int | None:
    match = re.match(r"father (\d+)", str(event.get("detail", "")))
    return int(match.group(1)) if match else None


@dataclass
class Lineage:
    """Parents and generation of every creature, rebuilt from the birth events."""
    founders: int
    parents: dict[int, tuple[int, int | None]] = field(default_factory=dict)
    gen: dict[int, int] = field(default_factory=dict)

    def add_birth(self, event: Event) -> None:
        child, mother, father = int(event["ident"]), int(event["other"]), father_of(event)
        self.parents[child] = (mother, father)
        self.gen[child] = 1 + max(self.generation(mother), self.generation(father) if father else 0)

    def generation(self, ident: int) -> int:
        return self.gen.get(ident, 0)

    def related(self, a: int, b: int) -> str | None:
        """Parent, child or sibling (sharing a parent), or None."""
        if b in self.parents.get(a, ()):
            return "its parent"
        if a in self.parents.get(b, ()):
            return "its own child"
        pa, pb = set(self.parents.get(a, ())) - {None}, set(self.parents.get(b, ())) - {None}
        return "its sibling" if pa & pb else None


def who(ident: int) -> str:
    return f"{name_of(ident)} (#{ident})"


def firsts_of_day(history: list[Event], today: list[Event], lineage_before: Lineage, lineage: Lineage) -> list[str]:
    """Things that had never happened before in this world, found from what was recorded, not from labels."""
    seen_causes = {death_cause(e) for e in history if e["kind"] == "death"}
    seen_gens = {lineage_before.generation(int(e["ident"])) for e in history if e["kind"] == "birth"}
    young_deaths_before = any(e["kind"] == "death" and lineage_before.generation(int(e["ident"])) > 0 for e in history)
    kin_kill_before = any(e["kind"] == "death" and kill_detail(e) is not None
                          and lineage_before.related(int(e["ident"]), kill_detail(e) or 0) for e in history)
    out: list[str] = []
    for e in today:
        t = when(e).strftime("%H:%M")
        if e["kind"] == "death":
            cause, victim = death_cause(e), int(e["ident"])
            if cause not in seen_causes:
                seen_causes.add(cause)
                how = f"killed by {who(kill_detail(e) or 0)}" if cause == "killed" else DEATH_WORDS.get(cause, cause)
                out.append(f"{t} first death of this kind ever: {who(victim)} {how}")
            if lineage.generation(victim) > 0 and not young_deaths_before:
                young_deaths_before = True
                out.append(f"{t} first world-born creature to die: {who(victim)} ({death_cause(e)})")
            killer = kill_detail(e)
            if killer is not None and not kin_kill_before and lineage.related(killer, victim):
                kin_kill_before = True
                out.append(f"{t} first killing within a family: {who(killer)} killed {lineage.related(killer, victim)}"
                           f" {who(victim)}")
        elif e["kind"] == "birth":
            g = lineage.generation(int(e["ident"]))
            if g not in seen_gens:
                seen_gens.add(g)
                out.append(f"{t} first ever generation-{g} birth: {who(int(e['ident']))}, to {who(int(e['other']))}"
                           f" and {who(father_of(e) or 0)}")
        elif e["kind"] not in ("weather", "paused", "resumed", "big bang") and \
                e["kind"] not in {h["kind"] for h in history}:
            out.append(f"{t} first '{e['kind']}' event ever: {e.get('detail', '')}")
    return out


def creatures(frame: Frame) -> list[dict[str, Any]]:
    """Replay creature records: [id, x, y, flags, energy*100, age*10, max_age, diet*100, brain, family]."""
    return [{"id": r[0], "x": r[1], "y": r[2], "energy": r[4] / 100, "age_h": r[5] / 10, "max_age_h": r[6],
             "diet": r[7] / 100, "brain": r[8], "family": r[9]} for r in frame.get("c", [])]


def edge_share(world: World, living: list[dict[str, Any]]) -> float:
    if not living:
        return 0.0
    far = world.size - 1 - EDGE
    return sum(1 for c in living if min(c["x"], c["y"]) <= EDGE or max(c["x"], c["y"]) >= far) / len(living)


def corner_groups(world: World, living: list[dict[str, Any]]) -> list[str]:
    """Creatures in each corner region (a quarter-side square), so the writer can talk about where they gather."""
    q = world.size // 4
    regions = {"north-west": (0, 0), "north-east": (world.size - q, 0), "south-west": (0, world.size - q),
               "south-east": (world.size - q, world.size - q)}
    out = []
    for label, (x0, y0) in regions.items():
        names = [name_of(c["id"]) for c in living if x0 <= c["x"] < x0 + q and y0 <= c["y"] < y0 + q]
        if names:
            more = "…" if len(names) > 12 else ""
            out.append(f"{label} corner: {len(names)} ({', '.join(sorted(names)[:12])}{more})")
    middle = [c for c in living if q <= c["x"] < world.size - q and q <= c["y"] < world.size - q]
    out.append(f"open middle of the map: {len(middle)}")
    return out


def mentioned_names(text: str, known: dict[str, int]) -> list[int]:
    words = set(re.findall(r"\b[A-Z][a-z]+\b", text))
    return sorted(known[w] for w in words if w in known)


def previous_episode(world: World, day: date) -> tuple[date, str] | None:
    earlier = day - timedelta(days=1)
    while earlier >= world.big_bang.date():
        if world.page(earlier).exists():
            return earlier, world.page(earlier).read_text(encoding="utf-8")
        earlier -= timedelta(days=1)
    return None


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def fmt(value: float | None, digits: int = 2) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


@dataclass
class DayFacts:
    text: str  # what the writer is given
    numbers: str  # the appendix, written as-is under the story
    summary_hint: str


def day_facts(world: World, day: date) -> DayFacts:
    if day < world.big_bang.date():
        raise ValueError(f"{world.name} began on {world.big_bang:%Y-%m-%d}; {day} is before its Big Bang")
    events = load_events(world)
    history = [e for e in events if when(e).date() < day]
    today = [e for e in events if when(e).date() == day]
    lineage_before, lineage = Lineage(world.founders), Lineage(world.founders)
    for e in history:
        if e["kind"] == "birth":
            lineage_before.add_birth(e)
            lineage.add_birth(e)
    for e in today:
        if e["kind"] == "birth":
            lineage.add_birth(e)

    frames = frames_for(world, day)
    start = creatures(frames[0]) if frames else []
    end = creatures(frames[-1]) if frames else []
    end_ids = {c["id"] for c in end}
    hourly: dict[int, int] = {}
    for f in frames:
        hourly.setdefault(datetime.fromisoformat(f["time"]).hour, len(f.get("c", [])))

    deaths = [e for e in today if e["kind"] == "death"]
    births = [e for e in today if e["kind"] == "birth"]
    causes = Counter(death_cause(e) for e in deaths)
    kills_today: dict[int, list[int]] = defaultdict(list)
    for e in deaths:
        if (k := kill_detail(e)) is not None:
            kills_today[k].append(int(e["ident"]))
    kills_ever: Counter[int] = Counter(k for e in events if when(e).date() <= day and e["kind"] == "death"
                                       if (k := kill_detail(e)) is not None)
    dead_ever = {int(e["ident"]) for e in events if when(e).date() <= day and e["kind"] == "death"}
    hours = Counter(when(e).hour for e in deaths)

    census = [r for r in load_census(world) if r["time"].date() == day]
    def census_mean(key: str) -> float | None:
        return mean([float(r[key]) for r in census if r.get(key) not in (None, "")])

    weather = [e["reading"] for e in today if e["kind"] == "weather"]
    temps = [w["temperature_c"] for w in weather if w.get("temperature_c") is not None]
    rain = sum(w.get("precipitation_mm") or 0 for w in weather)
    snow = sum(w.get("snowfall_cm") or 0 for w in weather)
    nature = [e for e in today if e["kind"] not in ("death", "birth", "weather", "resumed")]

    known = {name_of(i): i for i in {int(e["ident"]) for e in events if "ident" in e} | {c["id"] for c in end}}
    lines: list[str] = [f"# Facts for {world.name}, day {world.day_number(day)} ({day.isoformat()}, {day:%A})",
                        f"Big Bang: {world.big_bang:%Y-%m-%d %H:%M} with {world.founders} founders "
                        f"(ids 1–{world.founders} are generation 0). Map {world.size}×{world.size} tiles.",
                        "Names come from a creature's id and can repeat: two creatures may share a name. The #id"
                        " tells them"
                        " apart; if two share a name, tell them apart in the story (e.g. 'a second Talol').",
                        "A 'paused' event means the world stood still (its computer was off); no time passed for"
                        " the creatures.", ""]
    if frames:
        sizes = [len(f.get("c", [])) for f in frames]
        lines.append(f"Population: {len(start)} at {frames[0]['time'][11:16]} → {len(end)} at"
                     f" {frames[-1]['time'][11:16]} (lowest {min(sizes)}, highest {max(sizes)}).")
        lines.append("By hour: " + ", ".join(f"{h:02d}h {n}" for h, n in sorted(hourly.items())))
    lines.append(f"Births: {len(births)}. Deaths: {len(deaths)} — " +
                 ", ".join(f"{n} {c}" for c, n in causes.most_common()) + ".")
    if deaths:
        lines.append("Deaths by hour: " + ", ".join(f"{h:02d}h {n}" for h, n in sorted(hours.items())))
    lines += ["", "## Firsts (never happened before in this world)"]
    lines += [f"- {f}" for f in firsts_of_day(history, today, lineage_before, lineage)] or ["- none"]

    lines += ["", "## Kills today (killer: victims) — with the killer's all-time total and whether alive at day end"]
    for killer, victims in sorted(kills_today.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        state = "alive" if killer in end_ids else ("dead" if killer in dead_ever else "unknown")
        kin = [lineage.related(killer, v) for v in victims]
        lines.append(f"- {who(killer)}, all-time {kills_ever[killer]}, {state}: " +
                     ", ".join(f"{who(v)}{' — ' + k if k else ''}" for v, k in zip(victims, kin, strict=True)))
    if not kills_today:
        lines.append("- none")
    lines += ["", "## Every death today, in order"]
    for e in deaths:
        victim = int(e["ident"])
        extra = []
        if kills_ever[victim]:
            extra.append(f"had killed {kills_ever[victim]}")
        kids = [c for c, (m, f) in lineage.parents.items() if victim in (m, f)]
        if kids:
            extra.append(f"parent of {len(kids)}")
        if lineage.generation(victim):
            extra.append(f"generation {lineage.generation(victim)}")
        slayer = kill_detail(e)
        how = f"killed by {who(slayer)}" if slayer is not None else DEATH_WORDS.get(death_cause(e), death_cause(e))
        lines.append(f"- {when(e):%H:%M} {who(victim)} {how}{' (' + '; '.join(extra) + ')' if extra else ''}")
    lines += ["", "## Births today (child: mother + father)"]
    for e in births:
        child = int(e["ident"])
        lines.append(f"- {when(e):%H:%M} {who(child)}, generation {lineage.generation(child)}: "
                     f"{who(int(e['other']))} + {who(father_of(e) or 0)}")
    if not births:
        lines.append("- none")

    lines += ["", "## Where they are at day end"]
    if end:
        lines.append(f"On the map edge (within {EDGE} tile of the border): {edge_share(world, end):.0%}"
                     f" (start of day {edge_share(world, start):.0%}).")
        lines += [f"- {g}" for g in corner_groups(world, end)]
        families = Counter(c["family"] for c in end)
        big = [(f, n) for f, n in families.most_common(5) if n > 1]
        lines.append(f"Founding families with living members: {len(families)}." +
                     (" Largest: " + ", ".join(f"{name_of(f)}'s line {n}" for f, n in big) if big else ""))
        strongest = sorted(end, key=lambda c: -c["energy"])[:5]
        weakest = sorted(end, key=lambda c: c["energy"])[:5]
        lines.append("Best fed: " + ", ".join(f"{who(c['id'])} {c['energy']:.2f}" for c in strongest) +
                     ". Nearly empty: " + ", ".join(f"{who(c['id'])} {c['energy']:.2f}" for c in weakest) +
                     ". (Energy: 2.0 is full, 0 is death; breeding needs 1.3 and costs each parent 0.45.)")
        oldest = max(end, key=lambda c: c["age_h"])
        lines.append(f"Oldest: {who(oldest['id'])}, {oldest['age_h']:.0f} h of a {oldest['max_age_h']} h lifespan.")
        top = [(k, n) for k, n in kills_ever.most_common(5) if k in end_ids]
        if top:
            lines.append("Deadliest still alive: " + ", ".join(f"{who(k)} {n}" for k, n in top))

    lines += ["", "## Behaviour and traits (census, day means)"]
    lines.append(f"Mean diet {fmt(census_mean('mean_diet'))} (0 plants only, 1 meat only); mean brain size "
                 f"{fmt(census_mean('mean_brain'), 1)}; share of time moving {fmt(census_mean('move_rate'))}; "
                 f"attack rate {fmt(census_mean('attack_rate'), 4)}; gift rate {fmt(census_mean('gift_rate'), 4)}; "
                 f"copying others {fmt(census_mean('copy_rate'))}; scent marks {fmt(census_mean('mark_rate'))}; "
                 f"food on the map {fmt(census_mean('food'), 0)}; soil fertility {fmt(census_mean('fertility'))}.")
    if census:
        lines.append(f"Highest generation alive: {census[-1]['max_generation']}. Species: {census[-1]['species']}.")

    lines += ["", "## Weather and nature"]
    if temps:
        lines.append(f"{world.place}: {min(temps):.1f} to {max(temps):.1f} °C, rain {rain:.1f} mm, snow {snow:.1f} cm.")
    for e in nature:
        lines.append(f"- {when(e):%H:%M} {e['kind']}: {e.get('detail', '')}".rstrip(": "))
    if not temps and not nature:
        lines.append("- nothing recorded")

    previous = previous_episode(world, day)
    if previous:
        prev_day, prev_text = previous
        followed = [i for i in mentioned_names(prev_text, known)]
        lines += ["", f"## Creatures named in the previous episode ({prev_day.isoformat()}) — where they stand now"]
        for i in followed:
            if i in end_ids:
                c = next(c for c in end if c["id"] == i)
                lines.append(f"- {who(i)}: alive, energy {c['energy']:.2f}, kills all-time {kills_ever[i]}")
            elif i in dead_ever:
                d = next(e for e in events if e["kind"] == "death" and int(e["ident"]) == i)
                lines.append(f"- {who(i)}: dead since {d['time'][:16].replace('T', ' ')}")

    numbers = "\n".join([
        "| | |", "|---|---|",
        f"| Alive at day end | {len(end) if frames else '–'} |",
        f"| Births | {len(births)} |",
        f"| Deaths | {len(deaths)} ({', '.join(f'{n} {c}' for c, n in causes.most_common()) or 'none'}) |",
        f"| Highest generation | {census[-1]['max_generation'] if census else '–'} |",
        f"| On the map edge | {edge_share(world, end):.0%} |" if end else "| On the map edge | – |",
        f"| Mean diet (0 plants, 1 meat) | {fmt(census_mean('mean_diet'))} |",
        f"| Mean brain size | {fmt(census_mean('mean_brain'), 1)} |",
        (f"| Temperature ({world.place}) | {min(temps):.1f} to {max(temps):.1f} °C |" if temps
         else "| Temperature | – |"),
    ])
    hint = f"{len(births)} births, {len(deaths)} deaths, {len(end) if frames else '?'} alive"
    return DayFacts("\n".join(lines), numbers, hint)


def writer_args(writer: str) -> list[str] | str:
    """How the writer command is started. On Windows the line goes to the Windows shell exactly as written, so
    C:\\paths keep their backslashes and .cmd/.bat tools are found; elsewhere it is split like a shell would."""
    return writer if os.name == "nt" else shlex.split(writer)


def write_story(world: World, day: date, facts: DayFacts, writer: str, timeout_s: float) -> tuple[str, str, str]:
    """Hands the facts to the writer command; returns (title, one-line summary, story). Raises if it fails."""
    previous = previous_episode(world, day)
    prompt = resources.files("tessera").joinpath("chronicle_prompt.md").read_text(encoding="utf-8")
    prompt = (prompt.replace("{DAY}", str(world.day_number(day))).replace("{WORLD}", world.name)
              .replace("{SIZE}", str(world.size)))
    parts = [prompt, "", "<facts>", facts.text, "</facts>"]
    if previous:
        parts += ["", f"<previous_episode day=\"{previous[0].isoformat()}\">", previous[1], "</previous_episode>"]
    # Always UTF-8 both ways (Windows would otherwise use its legacy code page and fail on characters like →);
    # PYTHONUTF8 asks a Python writer to do the same.
    result = subprocess.run(writer_args(writer), shell=os.name == "nt", input="\n".join(parts),  # noqa: S602
                            capture_output=True, text=True, encoding="utf-8", errors="replace",
                            env={**os.environ, "PYTHONUTF8": "1"}, timeout=timeout_s, check=False)
    if result.returncode != 0 or not result.stdout.strip():
        raise RuntimeError(f"the writer failed for {day} (exit {result.returncode}): {result.stderr.strip()[:500]}")
    text = result.stdout.strip()
    title = re.search(r"^TITLE:\s*(.+)$", text, re.M)
    summary = re.search(r"^SUMMARY:\s*(.+)$", text, re.M)
    if not title or not summary:
        raise RuntimeError(f"the writer's reply for {day} lacks the TITLE and SUMMARY lines: {text[:300]}")
    story = re.sub(r"^(TITLE|SUMMARY):.*\n?", "", text, flags=re.M).strip()
    return title.group(1).strip(), summary.group(1).strip(), story


def render_page(world: World, day: date, title: str, summary: str, story: str, numbers: str) -> str:
    n = world.day_number(day)
    nav = [f"[← Day {n - 1}](day-{n - 1:04d}.md)"] if n > 1 else []
    nav += ["[All episodes](index.md)", f"[Day {n + 1} →](day-{n + 1:04d}.md)"]
    return "\n".join([
        f"# Day {n} · {title}", f"*{day:%A %d %B %Y} · {world.name}*", "", f"> {summary}", "", story, "",
        "## The day in numbers", "", numbers, "", "*Written from the world's own records.*", "", " · ".join(nav), ""])


def rebuild_index(world: World) -> None:
    episodes = []
    for path in sorted(world.pages.glob("day-*.md"), reverse=True):
        lines = path.read_text(encoding="utf-8").splitlines()
        title = lines[0].removeprefix("# ") if lines else path.stem
        summary = next((line.removeprefix("> ") for line in lines if line.startswith("> ")), "")
        episodes.append(f"- [{title}]({path.name}): {summary}")
    (world.pages / "index.md").write_text("\n".join([
        f"# {world.name}: the chronicle", "",
        f"One episode per world day since the Big Bang on {world.big_bang:%d %B %Y at %H:%M}. Newest first.", "",
        *episodes, ""]), encoding="utf-8")


def write_day(world: World, day: date, writer: str, timeout_s: float) -> Path:
    facts = day_facts(world, day)
    title, summary, story = write_story(world, day, facts, writer, timeout_s)
    path = world.page(day)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_page(world, day, title, summary, story, facts.numbers), encoding="utf-8")
    rebuild_index(world)
    return path


def finished_days_without_page(world: World) -> list[date]:
    """World days that are over (the world clock has passed midnight) and have no episode yet."""
    now = read_json(world.folder / "now.json")
    if not now:
        return []
    last = datetime.fromisoformat(now["time"]).date() - timedelta(days=1)
    day, out = world.big_bang.date(), []
    while day <= last:
        if not world.page(day).exists():
            out.append(day)
        day += timedelta(days=1)
    return out
