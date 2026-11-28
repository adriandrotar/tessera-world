"""What a viewer may see of a live world: names, a static description and a one-second snapshot.

Read-only by design: nothing here changes the world. The runner hands snapshots to the map page and saves
`info.json` and `now.json` in the world's folder, so a world that isn't running can still be shown.
"""
import hashlib
import re
from typing import Any

import numpy as np

from tessera import nature
from tessera.config import STEPS_PER_DAY, STEPS_PER_HOUR
from tessera.sim import Sim
from tessera.world import clock, daylight, season_factor

FIRST = ("bra", "ka", "lo", "mi", "ne", "ru", "sa", "ti", "vo", "ze", "fe", "ha", "jo", "ki", "lu", "ma", "no",
         "pe", "ri", "so", "ta", "ve", "ya", "zo", "dra", "el", "or", "is", "an", "u", "a", "e")
LATER = ("ba", "ka", "lo", "mi", "ne", "ru", "sa", "ti", "vo", "re", "di", "na", "la", "to", "ri", "me")
ENDINGS = ("", "", "n", "r", "l", "s", "k", "m")
MOVE_NAMES = ("stay", "N", "E", "S", "W")


def name_of(ident: int) -> str:
    """A stable, pronounceable name for a creature, made from its id alone (so it never changes)."""
    digest = hashlib.blake2b(int(ident).to_bytes(8, "little"), digest_size=8).digest()
    syllables = 2 + digest[0] % 2
    parts = [FIRST[digest[1] % len(FIRST)]] + [LATER[digest[2 + i] % len(LATER)] for i in range(syllables - 1)]
    word = "".join(parts) + ENDINGS[digest[5] % len(ENDINGS)]
    return word.capitalize()


def named(event: dict[str, Any]) -> dict[str, Any]:
    """The event with the names of everyone in it, so a viewer can name the dead too."""
    ids = [event.get("ident", 0)]
    if event.get("kind") == "birth":
        ids.append(event.get("other", 0))
    ids += [int(m) for m in re.findall(r"(?:father|killed by|outbreak:) (\d+)", str(event.get("detail", "")))]
    return {**event, "names": {str(i): name_of(int(i)) for i in ids if i}}


def static_info(sim: Sim, name: str) -> dict[str, Any]:
    g = sim.ground
    return {"world": name, "size": sim.params.size, "big_bang": sim.params.start.isoformat(timespec="seconds"),
            "seed": sim.seed, "terrain": g.terrain.astype(int).tolist(), "bushes": g.bushes.astype(int).tolist(),
            "cap": np.round(g.cap, 2).tolist()}


def _cells(mask: np.ndarray, values: np.ndarray | None = None) -> list[list[float]]:
    ys, xs = np.nonzero(mask)
    if values is None:
        return [[int(x), int(y)] for x, y in zip(xs, ys, strict=True)]
    return [[int(x), int(y), round(float(values[y, x]), 2)] for x, y in zip(xs, ys, strict=True)]


def snapshot(sim: Sim, name: str, recent: list[dict[str, Any]], sky: dict[str, Any] | None) -> dict[str, Any]:
    """Everything the map page shows, as plain JSON: about 10-40 KB."""
    p, g, pop, n = sim.params, sim.ground, sim.pop, sim.pop.n
    when = clock(p, sim.step_no)
    founders = pop.founder[:n]
    living_kids: dict[int, int] = {}
    for parent in np.concatenate([pop.mother[:n], pop.father[:n]]).tolist():
        if parent:
            living_kids[parent] = living_kids.get(parent, 0) + 1
    creatures = [
        {"id": int(pop.ident[i]), "name": name_of(int(pop.ident[i])), "family": int(founders[i]),
         "family_name": name_of(int(founders[i])), "gen": int(pop.generation[i]), "x": int(pop.x[i]),
         "y": int(pop.y[i]), "heading": MOVE_NAMES[int(pop.heading[i])], "energy": round(float(pop.energy[i]), 3),
         "water": round(float(pop.water[i]), 3), "age_h": round(float(pop.age[i]) / STEPS_PER_HOUR, 2),
         "max_age_h": round(float(pop.max_age[i]) / STEPS_PER_HOUR, 1), "diet": round(float(pop.diet[i]), 3),
         "brain": int(pop.brain_size[i]), "learning": round(abs(float(pop.eta[i])), 4),
         "copying": round(abs(float(pop.copying[i])), 4), "sick": bool(pop.sick_left[i] > 0),
         "immune": bool(pop.immune[i] > 0), "move": MOVE_NAMES[int(pop.last_move[i])],
         "ate": bool(pop.last_ate[i] > 0), "bit": bool(pop.last_bit[i] > 0),
         "colour": [int(c * 255) for c in pop.colour[i]], "mother": int(pop.mother[i]),
         "father": int(pop.father[i]), "kids_alive": living_kids.get(int(pop.ident[i]), 0)}
        for i in range(n)]
    return {
        "world": name, "step": sim.step_no, "time": when.isoformat(timespec="seconds"),
        "day": round(sim.step_no / STEPS_PER_DAY, 3), "daylight": round(daylight(when), 3),
        "cold": round(nature.felt_cold(g, p, when), 3), "season": round(season_factor(when), 3),
        "raining": bool(g.raining), "sky": sky,
        "nature": {"drought_h": round(g.drought_left / STEPS_PER_HOUR, 1),
                   "cold_snap_h": round(g.cold_snap_left / STEPS_PER_HOUR, 1),
                   "flood_h": round(g.flood_left / STEPS_PER_HOUR, 1), "burning": int((g.fire > 0).sum()),
                   "sick": int((pop.sick_left[:n] > 0).sum()), "rain_hours": int(g.rain_hours)},
        "food": np.round(g.food, 2).tolist(), "fertility": np.round(g.fertility, 1).tolist(),
        "meat": _cells(g.meat > 0.05, g.meat), "fire": _cells(g.fire > 0), "ash": _cells(g.ash > 0.05, g.ash),
        "flooded": _cells(g.flooded), "creatures": creatures, "recent": [named(e) for e in recent[-60:]],
    }
