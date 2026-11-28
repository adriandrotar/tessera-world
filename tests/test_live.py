import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from tessera.config import STEPS_PER_HOUR, Params
from tessera.files import RunLock, WorldBusyError
from tessera.live import Runner, Snapshot, WorldPaths, create, load, paths_for, save, weather_for
from tessera.replay import EVERY, Graves, Recorder
from tessera.replay import load as load_replay
from tessera.sim import Sim
from tessera.weather import Place, Reading, WeatherUnavailableError, parse

START = datetime(2026, 11, 21, 9, 0)


def params() -> Params:
    return Params(size=32, founders=300, start=START, pace=4.0)


def dry() -> Reading:
    return Reading("2026-11-21T09:00", 4.0, 0.0, 80.0)


def wet() -> Reading:
    return Reading("2026-11-21T09:00", 4.0, 1.2, 100.0)


def no_weather() -> Reading:
    raise WeatherUnavailableError("offline")


def world(tmp_path: Path, name: str, place: Place | None = None) -> WorldPaths:
    paths = paths_for(tmp_path, name)
    create(paths, 7, params(), place)
    return paths


def events(paths: WorldPaths) -> list[dict[str, object]]:
    with open(paths.events, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def same_world(a: Sim, b: Sim) -> bool:
    n = a.pop.n
    return (a.step_no == b.step_no and n == b.pop.n and bool(np.array_equal(a.pop.energy[:n], b.pop.energy[:n]))
            and bool(np.array_equal(a.pop.w2[:n], b.pop.w2[:n])) and bool(np.array_equal(a.ground.food, b.ground.food)))


def test_a_paused_and_resumed_world_carries_on_exactly_as_if_never_paused(tmp_path: Path) -> None:
    straight, paused = world(tmp_path, "a"), world(tmp_path, "b")
    Runner(straight, 0.0, None, []).run(1400)
    Runner(paused, 0.0, None, []).run(700)
    Runner(paused, 0.0, None, []).run(700)
    assert same_world(load(straight.checkpoint), load(paused.checkpoint))
    kinds = [e["kind"] for e in events(paused)]
    assert kinds[0] == "big bang" and kinds.count("resumed") == 2 and kinds.count("paused") == 2


def test_an_hour_leaves_a_census_line_replay_samples_and_every_birth_and_death(tmp_path: Path) -> None:
    paths = paths_for(tmp_path, "w")
    create(paths, 7, Params(size=16, founders=60, start=START, pace=4.0), None)
    Runner(paths, 0.0, None, []).run(STEPS_PER_HOUR + 1)
    census = paths.census.read_text(encoding="utf-8").splitlines()
    assert census[0].startswith("hour,alive") and len(census) == 2
    assert len(load_replay(paths.folder / "replay", 0, 1)) == STEPS_PER_HOUR // EVERY
    logged = events(paths)
    deaths = sum(e["kind"] == "death" for e in logged)
    births = sum(e["kind"] == "birth" for e in logged)
    assert 60 - deaths + births == load(paths.checkpoint).alive()


def test_the_big_bang_never_overwrites_a_world(tmp_path: Path) -> None:
    paths = world(tmp_path, "w")
    with pytest.raises(FileExistsError):
        create(paths, 8, params(), None)


@pytest.mark.parametrize("name", ["", "..", "a/b", "a\\b", "x:y"])
def test_world_names_must_work_as_folder_names_everywhere(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError):
        paths_for(tmp_path, name)


def test_real_rain_reaches_the_world_and_a_missing_reading_is_noted(tmp_path: Path) -> None:
    paths = world(tmp_path, "w", Place(51.51, -0.13, "London"))
    assert weather_for(paths) is not None
    runner = Runner(paths, 0.0, wet, [])
    runner.run(5)
    assert runner.sim.ground.raining and runner.sky is not None and runner.sky["place"] == "London"
    Runner(paths, 0.0, no_weather, []).run(5)
    assert any(e["kind"] == "weather missing" for e in events(paths))
    assert load(paths.checkpoint).step_no == 10


def test_a_world_with_made_up_weather_never_goes_online(tmp_path: Path) -> None:
    assert weather_for(world(tmp_path, "w")) is None


def test_a_world_where_everyone_died_ends_for_good(tmp_path: Path) -> None:
    paths = world(tmp_path, "w")
    sim = load(paths.checkpoint)
    sim.pop.energy[: sim.pop.n] = -1.0
    save(sim, paths.checkpoint)
    Runner(paths, 0.0, None, []).run(10)
    assert paths.ended.exists() and events(paths)[-1]["kind"] == "world ended"
    with pytest.raises(RuntimeError):
        Runner(paths, 0.0, None, [])


def test_the_map_page_gets_snapshots_without_slowing_the_world(tmp_path: Path) -> None:
    seen: list[Snapshot] = []
    paths = world(tmp_path, "w")
    Runner(paths, 0.0, None, [seen.append]).run(200)
    assert seen and seen[-1]["world"] == "w" and len(seen[-1]["creatures"]) > 0
    assert json.loads(paths.now.read_text(encoding="utf-8"))["step"] == 200


def test_rain_is_read_from_open_meteo_and_odd_replies_are_refused() -> None:
    reply = {"current": {"time": "2026-11-21T09:00", "temperature_2m": 3.1, "precipitation": 0.4, "cloud_cover": 100}}
    assert parse(reply).raining and parse(reply).temperature_c == 3.1
    with pytest.raises(WeatherUnavailableError):
        parse({"current": {"time": "x"}})


def test_a_place_is_lat_lon_and_an_optional_name() -> None:
    assert Place.parse("51.51, -0.13, London") == Place(51.51, -0.13, "London")
    assert Place.parse("-33.9,18.4").label == "-33.90, 18.40"
    for bad in ("47.5", "95,10", "a,b"):
        with pytest.raises(ValueError):
            Place.parse(bad)


def test_replay_keeps_a_sample_every_ten_seconds_and_graves_mark_the_dead(tmp_path: Path) -> None:
    paths = world(tmp_path, "w")
    runner = Runner(paths, 0.0, None, [])
    now = runner.snapshot()
    recorder = Recorder(tmp_path / "replay")
    for k in range(5):
        recorder.add({**now, "step": now["step"] + k * EVERY // 2})
    samples = load_replay(tmp_path / "replay", 0, 1)
    assert len(samples) == 3 and "food" in samples[0] and len(samples[0]["c"]) == len(now["creatures"])
    victim = now["creatures"][0]
    graves = Graves(tmp_path / "graves.json")
    after = {**now, "step": now["step"] + 2, "creatures": now["creatures"][1:],
             "recent": [{"kind": "death", "ident": victim["id"], "step": now["step"] + 1, "detail": "starved",
                         "names": {str(victim["id"]): victim["name"]}}]}
    graves.update({victim["id"]: (victim["x"], victim["y"])}, after)
    graves.save()
    assert Graves(tmp_path / "graves.json").graves == [{"id": victim["id"], "x": victim["x"], "y": victim["y"],
                                                         "step": now["step"] + 1, "cause": "starved",
                                                         "name": victim["name"]}]


def test_a_world_can_only_run_in_one_process_at_a_time(tmp_path: Path) -> None:
    paths = world(tmp_path, "w")
    with RunLock(paths.folder, "w"), pytest.raises(WorldBusyError, match="already running"):
        Runner(paths, 0.0, None, []).run(5)
    Runner(paths, 0.0, None, []).run(5)  # free again once the other run has stopped
    assert load(paths.checkpoint).step_no == 5
