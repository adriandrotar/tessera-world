"""The map server, the chronicle and the command line."""
import json
import os
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pytest

from tessera import cli
from tessera.chronicle import day_facts, load_events, open_world, write_day, writer_args
from tessera.config import STEPS_PER_HOUR, Params
from tessera.live import Runner, create, load, paths_for
from tessera.server import Latest, PortBusyError, serve
from tessera.view import name_of

START = datetime(2026, 11, 21, 23, 30)  # half an hour before midnight, so an hour spans two world days


@pytest.fixture(scope="module")
def home(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One small world, run for a world hour, shared by the tests below (they only read it)."""
    folder = tmp_path_factory.mktemp("home")
    paths = paths_for(folder, "w")
    create(paths, 3, Params(size=16, founders=60, start=START, pace=4.0), None)
    Runner(paths, 0.0, None, []).run(STEPS_PER_HOUR)
    return folder


def get(url: str) -> tuple[int, str, bytes]:
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, r.headers["Content-Type"], r.read()


def test_the_map_server_shows_the_page_the_world_and_nothing_else(home: Path) -> None:
    paths = paths_for(home, "w")
    server = serve(paths, Latest(paths), "127.0.0.1", 0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        status, kind, page = get(base + "/")
        assert status == 200 and kind.startswith("text/html") and b"<canvas" in page
        assert get(base + "/apple-touch-icon.png")[2][:8] == b"\x89PNG\r\n\x1a\n"
        now = json.loads(get(base + "/api/now")[2])
        assert now["world"] == "w" and now["creatures"]
        assert json.loads(get(base + "/api/world")[2])["size"] == 16
        assert json.loads(get(base + "/api/census")[2])[0]["alive"] > 0
        assert json.loads(get(base + "/api/events?limit=5")[2])
        assert json.loads(get(base + "/api/replay?hours=1&every=10")[2])["samples"]
        with pytest.raises(urllib.error.HTTPError) as missing:
            get(base + "/../seed.json")
        assert missing.value.code == 404
    finally:
        server.shutdown()


def test_names_are_stable_and_mostly_different() -> None:
    assert name_of(42) == name_of(42)
    assert len({name_of(i) for i in range(1, 301)}) > 250


def test_a_days_facts_come_only_from_what_the_world_recorded(home: Path) -> None:
    world = open_world(paths_for(home, "w"))
    facts = day_facts(world, START.date())
    assert facts.text.startswith("# Facts for w, day 1") and "Population:" in facts.text
    assert "| Births |" in facts.numbers


def test_a_writer_command_turns_the_facts_into_an_episode(home: Path, tmp_path: Path) -> None:
    world = open_world(paths_for(home, "w"))
    script = tmp_path / "writer.py"
    script.write_text("import sys\nprompt = sys.stdin.read()\nassert '<facts>' in prompt\n"
                      "print('TITLE: The First Night')\nprint('SUMMARY: Three hundred begin.')\nprint()\n"
                      "print('The founders wake on a lush map.')\n")
    page = write_day(world, START.date(), f'"{sys.executable}" "{script}"', 60.0)
    text = page.read_text(encoding="utf-8")
    assert text.startswith("# Day 1 · The First Night") and "The founders wake" in text
    assert "The First Night" in (page.parent / "index.md").read_text(encoding="utf-8")


def test_the_command_line_makes_runs_and_lists_worlds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    def tessera(*args: str) -> int:
        monkeypatch.setattr(sys, "argv", ["tessera", "--home", str(tmp_path), *args])
        with pytest.raises(SystemExit) as done:
            cli.main()
        return int(done.value.code or 0)

    assert tessera("new", "demo", "--seed", "1", "--size", "24", "--founders", "120") == 0
    assert tessera("run", "demo", "--fast", "--days", "0.01", "--no-map") == 0
    assert tessera("status", "demo") == 0
    assert tessera("list") == 0
    out = capsys.readouterr().out
    assert "Big Bang with 120 founders" in out and "demo: world day 0.01" in out
    assert tessera("new", "demo") == 1  # never overwritten
    assert tessera("status", "nobody") == 1
    assert "no world called nobody" in capsys.readouterr().err


def test_a_writer_that_never_answers_is_given_up_on(home: Path, tmp_path: Path) -> None:
    world = open_world(paths_for(home, "w"))
    script = tmp_path / "silent.py"
    script.write_text("import time\ntime.sleep(5)\n")
    with pytest.raises(subprocess.TimeoutExpired):
        write_day(world, START.date(), f'"{sys.executable}" "{script}"', 1.0)


def test_a_day_before_the_big_bang_has_no_facts(home: Path) -> None:
    world = open_world(paths_for(home, "w"))
    with pytest.raises(ValueError, match="before its Big Bang"):
        day_facts(world, date(2020, 1, 1))


def test_a_half_written_last_event_is_skipped(tmp_path: Path) -> None:
    paths = paths_for(tmp_path, "w")
    create(paths, 3, Params(size=16, founders=60, start=START, pace=4.0), None)
    with open(paths.events, "a", encoding="utf-8") as f:
        f.write('{"kind": "birth", "ti')
    assert [e["kind"] for e in load_events(open_world(paths))] == ["big bang"]


def test_writer_commands_are_split_like_a_shell_would() -> None:
    expected = 'llm -m "big model"' if os.name == "nt" else ["llm", "-m", "big model"]
    assert writer_args('llm -m "big model"') == expected


def test_the_map_only_answers_to_local_names_unless_shared(home: Path) -> None:
    paths = paths_for(home, "w")
    server = serve(paths, Latest(paths), "127.0.0.1", 0)
    port = server.server_address[1]
    try:
        request = urllib.request.Request(f"http://127.0.0.1:{port}/api/world", headers={"Host": f"evil.example:{port}"})
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(request, timeout=10)
        assert refused.value.code == 403
        assert get(f"http://localhost:{port}/api/world")[0] == 200
    finally:
        server.shutdown()
        server.server_close()


def test_a_busy_port_is_explained(home: Path) -> None:
    paths = paths_for(home, "w")
    first = serve(paths, Latest(paths), "127.0.0.1", 0)
    try:
        with pytest.raises(PortBusyError, match="try --port"):
            serve(paths, Latest(paths), "127.0.0.1", first.server_address[1])
    finally:
        first.shutdown()
        first.server_close()


def test_a_port_another_program_holds_on_every_address_is_busy(home: Path) -> None:
    # On macOS, binding 127.0.0.1 next to someone else's 0.0.0.0 listener would otherwise succeed and steal it
    other = socket.socket()
    other.bind(("0.0.0.0", 0))
    other.listen()
    paths = paths_for(home, "w")
    try:
        with pytest.raises(PortBusyError, match="try --port"):
            serve(paths, Latest(paths), "127.0.0.1", other.getsockname()[1])
    finally:
        other.close()


def test_bad_numbers_are_refused_before_anything_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for args in (["run", "x", "--speed", "0"], ["run", "x", "--days", "-1"], ["new", "x", "--founders", "0"],
                 ["new", "x", "--size", "3"], ["new", "x", "--start", "yesterday"]):
        monkeypatch.setattr(sys, "argv", ["tessera", "--home", str(tmp_path), *args])
        with pytest.raises(SystemExit) as done:
            cli.main()
        assert done.value.code == 2, args


def test_the_same_seed_and_start_give_the_same_world(tmp_path: Path) -> None:
    worlds = []
    for name in ("a", "b"):
        paths = paths_for(tmp_path, name)
        create(paths, 9, Params(size=16, founders=40, start=START, pace=4.0), None)
        Runner(paths, 0.0, None, []).run(300)
        worlds.append(load(paths.checkpoint))
    assert np.array_equal(worlds[0].ground.food, worlds[1].ground.food)
    assert np.array_equal(worlds[0].pop.energy[:worlds[0].pop.n], worlds[1].pop.energy[:worlds[1].pop.n])


def test_a_fast_forward_shows_its_progress(capsys: pytest.CaptureFixture[str]) -> None:
    report = cli.progress(0.1)
    for day in (0.2, 0.26, 0.3, 0.5, 0.74, 1.01):
        report({"day": day, "creatures": [{}] * 7})
    assert capsys.readouterr().out.splitlines() == [
        "  world day 0.25: 7 alive", "  world day 0.50: 7 alive", "  world day 1.00: 7 alive"]
