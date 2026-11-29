# Tessera

**A living pixel world that you only watch.** Three hundred creatures are born with random brains. Everything else
comes from evolution, from learning during their lives and from copying each other. The world runs in real time, for
weeks, and nobody steers it.

![The map of a world just after its Big Bang](docs/map.png)

Most evolution simulators are built to show a graph going up. Tessera is built to be followed like a nature documentary.
Every creature has a name, a family and a story you can trace: who its parents were, its children, who it killed and
how it died. A world keeps a full record of itself, and each day can be turned into an episode of its own chronicle.

## What happens in a world

- **Minds.** Each creature has a small recurrent neural network: 66 senses in (plants and meat nearby, terrain, the
  smell of food and water a few tiles off, neighbours' kinship, colour and strength, voices, scent marks, hunger,
  thirst, cold, age, daylight, illness, smoke) and 11 decisions out (move, eat or drink, mate, give food, call out,
  leave a scent mark).
- **Evolution.** Children inherit a mix of both parents' genes with small mutations: their starting brain, how big
  that brain is, how fast they learn, how long they live, their colour, their diet and how strongly they copy others.
  A bigger brain costs more energy to run.
- **Learning in life.** A creature's decisions shift with experience: whatever it did just before a pleasant surprise
  becomes more likely, and the change slowly fades back toward the brain it was born with. What it learns is never
  inherited.
- **Culture.** A creature watches the neighbour that is doing best and leans toward what that neighbour just did.
  Knowledge only passes on by being copied.
- **Killing starts as an accident.** There is no attack instinct. A hungry creature trying to eat on bare ground bites
  whoever it faces, and the meat-eaters grow out of that.
- **Nature runs itself.** Seasons and day and night, droughts, wildfires that leave fertile ash, cold snaps, floods
  after long rain, overgrazed soil and contagious illness. Rain can come from the made-up weather or from the real
  weather of a place you choose.
- **Life runs at a documentary pace.** Lives last about a day, elders survive a week or more, and a month of real time
  is about fourteen generations.

Nothing is scripted. A world can thrive, collapse, split into rival families or die out entirely, and when everyone
is dead it stays dead.

## Get started

You need Python 3.11 or newer. It runs on macOS, Windows and Linux.

```bash
git clone https://github.com/adriandrotar/tessera-world.git
cd tessera-world
python3 -m venv .venv               # Windows: py -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -e .

tessera new my-world                # the Big Bang
tessera run my-world --open         # runs in real time and opens the map in your browser
```

Ctrl-C pauses the world, and `tessera run my-world` picks it up exactly where it stopped. No world time passes while
it isn't running.

| Command | What it does |
|---|---|
| `tessera new NAME` | A Big Bang. `--seed` with `--start` makes it repeatable, `--size` and `--founders` change the world, `--weather 51.51,-0.13,London` takes its rain from a real place |
| `tessera run NAME` | Runs the world with its map at http://127.0.0.1:8097. `--speed 60` runs an hour every minute, `--fast --days 3` fast-forwards three days, `--port 8098` runs a second world beside the first |
| `tessera view NAME` | The map of a world that isn't running |
| `tessera status NAME`, `tessera list` | Where your worlds stand |
| `tessera chronicle NAME YYYY-MM-DD` | Everything that happened that world day, from the world's own records |

The map shows the live world, every creature's family, hunger and history, the elders, the graves of the last day,
a replay of the last 24 hours and charts of how the population and its traits change.

## The chronicle

`tessera chronicle my-world 2026-11-23` prints a day's facts: births and deaths in order, killers and their victims,
firsts (the first death of a kind, the first killing within a family), where the creatures gathered, the weather and
the numbers.

To turn those facts into an episode, give it a writer: any command that reads a prompt on standard input and prints
the story (in UTF-8), such as a local language model or a hosted one behind a small script.

```bash
tessera chronicle my-world 2026-11-23 --writer "my-llm-command"
tessera chronicle my-world --catch-up --writer "my-llm-command"     # every finished day without an episode
```

The writer is told to use only the facts, so it can't invent events. Episodes are saved as Markdown in the world's
`chronicle/` folder.

## Where worlds live

In `~/tessera-worlds/<name>/`, or wherever `--home` or the `TESSERA_HOME` variable points. A world is plain files:

- `seed.json`: the seed and every setting, written once at the Big Bang;
- `events.jsonl`: every birth, death and act of nature, one per line;
- `census.csv`: an hourly census of the population and its traits;
- `checkpoint.pkl.gz` and `snapshots/`: the full state, saved every few minutes and once per world day;
- `replay/`: a sample every 10 world seconds, used by the map's replay and the chronicle.

A world uses about 10 MB of disk per world day (mostly the replay), so about 300 MB a month.

Checkpoints are Python pickles, which can run code when they are opened. Only keep worlds you made yourself in your
worlds folder: `tessera list` and `status` open every world in it.

## Under the hood

Plain Python and NumPy. Creatures are stored as columns of arrays, so all their minds think in one batch. The same
seed, start time, settings and weather give exactly the same world, and pausing and resuming changes nothing. Every tunable number
is in [`tessera/config.py`](tessera/config.py), with notes on what went wrong when it was set differently.

```bash
pip install -e ".[dev]"
pytest -q && ruff check . && mypy
```

## Related work

Tessera stands on a long line of artificial-life projects, among them Polyworld, Avida and The Bibites. What it adds is
the point of view: a single persistent world in real time, watched rather than optimised, and told as a story.

## License

MIT. See [LICENSE](LICENSE).
