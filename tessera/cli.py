"""The `tessera` command.

    tessera new my-world                     # the Big Bang: a new world, 300 founders with random brains
    tessera run my-world                     # live, in real time, with the map at http://127.0.0.1:8097
    tessera run my-world --speed 60          # an hour of world time every minute
    tessera run my-world --fast --days 3     # fast-forward three world days, as fast as the computer allows
    tessera view my-world                    # only the map, for a world that isn't running
    tessera status my-world
    tessera list
    tessera chronicle my-world 2026-11-23    # what happened that day, from the world's own records

Worlds live in ~/tessera-worlds (or --home, or the TESSERA_HOME variable).
"""
import argparse
import csv
import gzip
import pickle
import sys
import time
import webbrowser
from datetime import date, datetime
from pathlib import Path

from tessera import __version__
from tessera.chronicle import WRITER_TIMEOUT_S, day_facts, finished_days_without_page, open_world, write_day
from tessera.config import STEPS_PER_DAY, Params
from tessera.files import RunLock
from tessera.live import (
    REAL_TIME,
    Listener,
    Runner,
    Snapshot,
    WorldPaths,
    create,
    default_home,
    install_signal_handlers,
    load,
    paths_for,
    restore_signal_handlers,
    settings,
    weather_for,
)
from tessera.server import Latest, serve
from tessera.weather import Place
from tessera.world import clock

DEFAULT_PORT = 8097


def _now() -> datetime:
    return datetime.now().astimezone().replace(microsecond=0, tzinfo=None)


def positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be above 0, got {text}")
    return value


def positive_float(text: str) -> float:
    value = float(text)
    if not value > 0 or value == float("inf"):
        raise argparse.ArgumentTypeError(f"must be a number above 0, got {text}")
    return value


def map_size(text: str) -> int:
    value = int(text)
    if not 8 <= value <= 255:
        raise argparse.ArgumentTypeError(f"must be 8 to 255 tiles, got {text}")
    return value


def start_time(text: str) -> datetime:
    try:
        when = datetime.fromisoformat(text)
        if when.tzinfo is not None:
            when = when.astimezone()  # the world clock runs on this computer's local time
        return when.replace(tzinfo=None, microsecond=0)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected a date and time like 2026-11-23T08:00, got {text}") from error


def cmd_new(args: argparse.Namespace) -> int:
    paths = paths_for(args.home, args.name)
    seed = args.seed if args.seed is not None else int(time.time()) % 1_000_000
    place = Place.parse(args.weather) if args.weather else None
    if args.founders > args.size * args.size // 2:
        raise ValueError(f"{args.founders} founders don't fit on a {args.size}x{args.size} map; try a bigger --size")
    params = Params(size=args.size, founders=args.founders, start=args.start or _now(),
                    synthetic_weather=place is None, pace=args.pace)
    sim = create(paths, seed, params, place)
    rain = f"rain from {place.label}" if place else "made-up weather"
    print(f"{args.name}: Big Bang with {sim.alive()} founders on a {args.size}x{args.size} map (seed {seed}, {rain}).")
    print(f"Saved in {paths.folder}. Start it with: tessera run {args.name}")
    return 0


def _map_url(host: str, port: int) -> str:
    return f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}"


def progress(start_day: float) -> Listener:
    """For a fast-forward: a line every quarter of a world day, so a run of many minutes visibly moves."""
    shown = int(start_day * 4)

    def report(now: Snapshot) -> None:
        nonlocal shown
        quarter = int(float(now["day"]) * 4)
        if quarter > shown:
            shown = quarter
            print(f"  world day {quarter / 4:.2f}: {len(now['creatures'])} alive", flush=True)

    return report


def cmd_run(args: argparse.Namespace) -> int:
    paths = paths_for(args.home, args.name)
    settings(paths)  # a friendly error if there is no such world
    if paths.ended.exists():
        print(f"{args.name} has ended ({paths.ended.read_text().strip()}): everyone died. Make a new one.")
        return 0
    with RunLock(paths.folder, args.name):
        pass  # refuse a world that is already running before saying anything (run() holds the lock for real)
    listeners: list[Listener] = []
    seconds_per_step = 0.0 if args.fast else REAL_TIME / args.speed
    runner = Runner(paths, seconds_per_step, weather_for(paths), listeners)
    if args.fast:
        listeners.append(progress(runner.sim.step_no / STEPS_PER_DAY))
    server = None
    if not args.no_map:
        latest = Latest(paths)
        listeners.append(latest)
        server = serve(paths, latest, args.host, args.port)
        url = _map_url(args.host, args.port)
        print(f"The map: {url}")
        if args.open:
            webbrowser.open(url)
    replaced = install_signal_handlers(runner)
    try:
        steps = round(args.days * STEPS_PER_DAY) if args.days is not None else None
        pace = ("as fast as possible" if args.fast else "in real time" if args.speed == 1
                else f"at {args.speed:g}x speed")
        print(f"{args.name}: running {pace} from world day {runner.sim.step_no / STEPS_PER_DAY:.2f}. "
              "Ctrl-C pauses it.", flush=True)
        runner.run(steps)
    finally:
        restore_signal_handlers(replaced)
        if server is not None:
            server.shutdown()
            server.server_close()
    sim = runner.sim
    state = "has ended: everyone died" if paths.ended.exists() else "is paused"
    print(f"{args.name} {state} at world day {sim.step_no / STEPS_PER_DAY:.2f} with {sim.alive()} alive.")
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    paths = paths_for(args.home, args.name)
    settings(paths)
    server = serve(paths, Latest(paths), args.host, args.port)
    url = _map_url(args.host, args.port)
    print(f"The map of {args.name} (not running, so it shows the last saved moment): {url}. Ctrl-C to stop.")
    if args.open:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.shutdown()
    return 0


def status_lines(paths: WorldPaths) -> list[str]:
    sim = load(paths.checkpoint)
    lines = [f"{paths.name}: world day {sim.step_no / STEPS_PER_DAY:.2f}, world clock "
             f"{clock(sim.params, sim.step_no):%Y-%m-%d %H:%M}, {sim.alive()} alive"]
    if paths.census.exists():
        with open(paths.census, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if rows:
            last = rows[-1]
            lines.append(f"last census (hour {float(last['hour']):.0f}): generation {last['max_generation']}, "
                         f"mean brain {float(last['mean_brain']):.1f}, diet {float(last['mean_diet']):.2f}, "
                         f"births {last['births']}, starved {last['starved']}, killed {last['killed']}")
    if paths.ended.exists():
        lines.append(f"ended at {paths.ended.read_text().strip()}")
    return lines


def cmd_status(args: argparse.Namespace) -> int:
    paths = paths_for(args.home, args.name)
    settings(paths)
    print("\n".join(status_lines(paths)))
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    worlds = sorted(p.name for p in args.home.glob("*") if (p / "seed.json").exists()) if args.home.exists() else []
    if not worlds:
        print(f"No worlds in {args.home} yet. Make one with: tessera new my-world")
    for name in worlds:
        try:
            print(status_lines(paths_for(args.home, name))[0])
        except UNREADABLE as error:
            print(f"{name}: can't be read ({error})")
    return 0


def cmd_chronicle(args: argparse.Namespace) -> int:
    paths = paths_for(args.home, args.name)
    world = open_world(paths)
    if args.catch_up:
        if not args.writer:
            raise SystemExit("--catch-up writes episodes, so it needs --writer")
        days = finished_days_without_page(world)
        print(f"{world.name}: {len(days)} finished day(s) without an episode")
        for day in days:
            print(f"  wrote {write_day(world, day, args.writer, args.writer_timeout)}", flush=True)
        return 0
    if args.day is None:
        raise SystemExit("give a day (YYYY-MM-DD), or --catch-up")
    if args.writer:
        print(write_day(world, args.day, args.writer, args.writer_timeout))
    else:
        facts = day_facts(world, args.day)
        print(facts.text, "\n\n## The day in numbers\n", facts.numbers, sep="\n")
    return 0


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="tessera", description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    top.add_argument("--version", action="version", version=f"tessera {__version__}")
    top.add_argument("--home", type=Path, default=default_home(), help="the folder worlds live in")
    sub = top.add_subparsers(dest="command", required=True)

    new = sub.add_parser("new", help="a Big Bang: create a new world")
    new.add_argument("name")
    new.add_argument("--seed", type=int,
                     help="the same seed, --start and settings give the same world (default: random)")
    new.add_argument("--size", type=map_size, default=32, help="map width and height in tiles (default 32)")
    new.add_argument("--founders", type=positive_int, default=300, help="creatures at the Big Bang (default 300)")
    new.add_argument("--start", type=start_time, metavar="YYYY-MM-DDTHH:MM",
                     help="the world clock at the Big Bang (default: now); with the same --seed, the same world")
    new.add_argument("--pace", type=positive_float, default=4.0,
                     help="how many times slower life runs than the clock (default 4: lives of about a day)")
    new.add_argument("--weather", metavar="LAT,LON[,NAME]",
                     help="take rain from a real place's weather (needs internet), e.g. 51.51,-0.13,London")
    new.set_defaults(func=cmd_new)

    run = sub.add_parser("run", help="run a world (Ctrl-C pauses it; run again to resume)")
    run.add_argument("name")
    run.add_argument("--speed", type=positive_float, default=1.0, help="1 = real time (default)")
    run.add_argument("--fast", action="store_true", help="as fast as the computer allows")
    run.add_argument("--days", type=positive_float, help="stop after this many world days")
    run.add_argument("--no-map", action="store_true", help="don't serve the map page")
    run.add_argument("--open", action="store_true", help="open the map in a browser")
    run.add_argument("--host", default="127.0.0.1", help="0.0.0.0 shows the map to other devices on your network")
    run.add_argument("--port", type=int, default=DEFAULT_PORT)
    run.set_defaults(func=cmd_run)

    view = sub.add_parser("view", help="the map of a world that isn't running")
    view.add_argument("name")
    view.add_argument("--open", action="store_true")
    view.add_argument("--host", default="127.0.0.1")
    view.add_argument("--port", type=int, default=DEFAULT_PORT)
    view.set_defaults(func=cmd_view)

    status = sub.add_parser("status", help="where a world stands")
    status.add_argument("name")
    status.set_defaults(func=cmd_status)

    listing = sub.add_parser("list", help="every world in the home folder")
    listing.set_defaults(func=cmd_list)

    chronicle = sub.add_parser("chronicle", help="a day's story, from the world's own records")
    chronicle.add_argument("name")
    chronicle.add_argument("day", nargs="?", type=date.fromisoformat, help="the world day (YYYY-MM-DD)")
    chronicle.add_argument("--writer", metavar="CMD",
                           help="a command that reads a prompt on stdin and prints the episode; without it, the "
                                "day's facts are printed")
    chronicle.add_argument("--catch-up", action="store_true", help="write every finished day without an episode")
    chronicle.add_argument("--writer-timeout", type=positive_float, default=WRITER_TIMEOUT_S, metavar="SECONDS",
                           help=f"give up on the writer after this long (default {WRITER_TIMEOUT_S})")
    chronicle.set_defaults(func=cmd_chronicle)
    return top


# A world folder that can't be read: missing, half-written, corrupt or not a world at all.
UNREADABLE = (OSError, EOFError, TypeError, ValueError, pickle.UnpicklingError, gzip.BadGzipFile)


def main() -> None:
    # Printed text is UTF-8 everywhere, also when Windows output goes to a file or a pipe (its default can't
    # encode characters such as the arrows in the chronicle).
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    args = parser().parse_args()
    try:
        code = args.func(args)
    except (*UNREADABLE, RuntimeError) as error:
        print(f"tessera: {error}", file=sys.stderr)
        code = 1
    sys.exit(code)


if __name__ == "__main__":
    main()
