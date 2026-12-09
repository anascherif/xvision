<p align="center">
  <img src="docs/banner.png" alt="xvision: tells whether someone is in the room, and whether they are moving, from the WiFi signal alone" width="100%">
</p>

xvision tells whether someone is in a room, and whether they are moving or keeping still, by watching how
the WiFi signal changes as it crosses the room. It uses two ESP32-S3 boards and the home router that is
already there. There is no camera, no microphone and nothing on the person. Everything is shown live in a
3D model of the room.

<p align="center">
  <img src="docs/tour.gif" alt="Simulated tour of the dashboard: a person comes in from the kitchen, sits and stands at the desk, lies on the bed, jumps, squats and waves in the middle, sits on the other bed, walks out to the kitchen, and is no longer seen once they keep still behind the wall" width="100%">
</p>

<p align="center"><sub>A simulated tour at 2x speed (<code>python app/server.py --tour</code>): a scripted person and a
synthetic signal go through every activity and every zone of my room, then into the kitchen behind the door
wall, where walking still shows and keeping still does not. It shows what the dashboard is built to show, not
a measurement: in my room, naming the activity and the zone only held up within one session (see below).</sub></p>

## Best results

| What | Best score | Measured on |
|---|---|---|
| Someone moving in the room is noticed | 100% | default mode, rounds 3 and 4 (207 decisions)* |
| The empty room is recognised | 100% | default mode, round 3 (9 decisions)* |
| Someone keeping still is noticed, from their breathing | 95% | default mode, round 4 (118 decisions)* |
| Nobody, keeping still, walking or exercising | 90% | trained model: learned round 2, tested on round 1 (79% the other way round) |
| Someone keeping still, recognised as keeping still | 99% | trained model: learned round 2, tested on round 1 |
| Walking, and the empty room, each recognised | 100% | trained model: learned round 1, tested on round 2 |
| Which activity (seven in that round) | 70% (chance: 18%) | trained model: learned round 1, tested on round 2 |
| Which of five spots, or nobody | 63% (chance: 17%) | trained model: learned round 2, tested on round 1 |

Every trained model was tested on a recording round it never saw. \*The default mode needs no training,
but I chose its settings (the 2.5x movement threshold, the quiet level, the 0.35 breathing threshold and
the 6 second hold) by trying them on rounds 3 and 4, so its scores on those rounds are not fully
independent. "Chance" is what always answering the most common label would score. The trained scores held
while the boards stayed as they were; after a restart they dropped, which the sections below explain.

## What it can tell you

The dashboard answers one question at a time, with no training: **is the room empty, is someone keeping
still, or is someone moving?** These are the numbers it scored on two recording rounds, played back through
the dashboard's own code (`tools/evaluate.py`):

| What was really happening | Round 3 | Round 4 |
|---|---|---|
| Empty room, shown as empty | 100% (9 decisions) | 81% (57) |
| Someone keeping still, shown as someone here | 92% (118) | 95% (118) |
| Someone moving, shown as someone here | 100% (103) | 100% (104) |
| Someone moving, shown as "moving" | 97% | 67% |

Each recording is scored from 16 seconds in, because that is how long the dashboard needs to let go of the
previous state (a 10 second breathing window plus a 6 second hold). Round 4's 81% comes from one short
empty recording where a single borderline breathing reading kept "someone here" on screen.

What it does not do: it does not count people, it does not give coordinates, and it does not name
activities reliably. Why it stopped trying is the most useful part of this project, below.

## How it works

Every WiFi frame starts with a known training sequence. The receiver compares what arrived with what was
sent and gets, for each of 52 subcarriers, how much the signal was weakened on the way. That table is the
Channel State Information (CSI). A person in the room adds and blocks reflections, so the CSI of every
path that crosses them changes: fast when they move, and with a slow 0.15 to 0.6 Hz rhythm when they sit
still and breathe.

<p align="center">
  <img src="docs/diagrams/architecture.png" alt="Architecture: router and two ESP32-S3 boards form four signal paths, the boards stream CSI over UDP to the Python hub, which feeds the live rule, the optional trained models and the recorder; the server streams the state to a three.js dashboard" width="760">
</p>

1. **Four signal paths.** The router talks to both boards, and the boards talk to each other: router to
   board 1, router to board 2, board 1 to board 2, board 2 to board 1. Each board streams the CSI of every
   frame it hears over UDP, about 11 to 26 frames per second per path.
2. **Hub** (`app/hub.py`). Parses the boards' binary frames, keeps the 52 usable subcarriers (the slots
   differ between 20 and 40 MHz frames, so they were mapped from real frames), divides every frame by its
   own mean to cancel the radio's automatic gain, and keeps a short history per path. It also watches the
   boards' status packets and warns when a board keeps restarting, which on these boards means weak power.
3. **Live rule** (`app/live_rule.py`), the default. Each path learns its own quiet level: the 20th
   percentile of its movement over the last 10 minutes. A path moving at 2.5 times its quiet level means
   someone is moving. Otherwise, if the strongest slow rhythm on any path has at least 35% of its energy in
   the breathing band (`app/breathing.py`), someone is keeping still. The empty state is held back 6
   seconds so a still person does not flicker away.
4. **Server** (`app/server.py`). Decides twice a second and streams the state to the browser ten times a
   second with Server-Sent Events. The 3D page (`app/web/room3d.js`, three.js) draws the router, the boards
   and the paths, makes each path glow with its movement, and puts a light on the path that sees the person
   most.

## How the training works

The trained modes are machine learning: supervised classification. I show the model labelled examples
(this stretch of signal is "walking", this one is "nobody"), it learns which signal patterns go with which
label, and then it labels signal it has never seen. It is classical machine learning on measured features,
not a neural network. The default mode is not trained at all: it is a rule that calibrates itself on each
path.

1. **Recording.** The training page (`/train.html`) walks you through each step with a countdown to get
   into place: 25 to 40 seconds per activity (nobody, standing, walking, sitting, lying, squatting,
   jumping, waving) and 20 seconds per spot (the desk, my bed, the other bed, the door, the middle,
   nobody). Every recording is saved raw in `data/raw`, so it can be reused later. I made four rounds:
   54 recordings in all.
2. **Windows.** Each recording is cut into 3 second windows, a new one every half second: 2,181 windows.
3. **Features.** For each window and each of the four paths, 160 numbers: the average level of each of
   the 52 subcarriers, how much each one varies, how much each one changes from frame to frame, and the
   energy of the strongest change in four rhythm bands (0 to 0.5, 0.5 to 1.5, 1.5 to 3 and 3 to 6 Hz). The
   activity model leaves out the average levels, which drift between sessions, and uses 432 numbers per
   window. The spot model keeps them on the two router paths: 536 numbers.
4. **Model.** ExtraTrees (`app/models.py`): 300 decision trees, each grown on random splits of those
   numbers; the answer is their vote. A k-nearest-neighbours model is trained next to it as a simple
   baseline the trees have to beat. Gradient boosting did worse in an early test: with only 35 to 55
   windows per label in a round, it split on features that only happened to separate the training round.
5. **Testing.** Trained on one round, scored on another. Never on a random share of the same recordings:
   neighbouring windows overlap by 2.5 seconds, so a random split would test the model on what it
   has already seen and give a score that means little. Once scored, the model that goes live is
   retrained on every round, the test round included.
6. **Live.** The model labels every half second. The dashboard averages the last 10 answers and only
   changes the label once a new one has led 4 times in a row, so one noisy window does not flip it.

`python tools/rebuild.py` rebuilds every window from `data/raw` and retrains both models, after scoring
them on the latest round.

## The modes I tried, and why the default needs no training

I recorded four rounds in my room with the training page (`/train.html`), which walks you through each
activity with a countdown. Rounds 1 and 2 were with board 2 higher on the desk. Before round 3 I lowered it
by half a metre. Between rounds 3 and 4 both boards restarted when I swapped their chargers. Every model
was trained on one round and tested on the next one, never on a random split of the same recording.

| Mode | What it names | Round 1 to round 2 | Round 3 to round 4 |
|---|---|---|---|
| Eight activities | nobody, standing, sitting, lying, walking, squatting, jumping, waving | 70% (largest class 18%) | 27% (largest class 17%) |
| Four groups | nobody, still, walking, exercising | 79% (largest class 37%) | 61% (largest class 35%) |
| Spot | the desk, my bed, the other bed, the door, the middle, empty | 56% (largest class 17%) | 16% (largest class 17%) |
| Three states, no training (default) | empty, keeping still, moving | not needed | see the table above |

Round 1 had no lying down, so the first row has seven activities there. Trained the other way round (on
the later round, tested on the earlier one) the picture is the same: 62%, 90% and 63% for rounds 1 and 2,
35%, 80% and 17% for rounds 3 and 4.

**Eight activities** (ExtraTrees, 300 trees, on 3 second windows of each path's variation, spread and band
energies). Within one setup it recognised walking and the empty room almost every time. The rest depended
on which round it learned from: sitting was right 89% of the time when trained on round 1, and 9% when
trained on round 2. Jumping, squatting and waving were often mixed up.

**Four groups.** Merging the look-alike activities raised the score, but after the restart it did not
recognise the empty room in a single window.

**Spot.** Where in the room the person is. This uses the shape of the signal across the subcarriers, which
is also what changes most when a board restarts or moves. After the restart it fell to chance. The
dashboard still has the spot model, but hides its guess unless it scored at least 70% on a held-out round.

**Three states, no training.** The reason the trained modes broke is measurable. On the router to board 1
path, the empty room's movement level was 0.104 in round 3 and 0.030 in round 4, after the restart.
Walking went from 0.329 to 0.058. A model that learned the absolute levels of one session reads the next
session wrong. So the default mode compares each path only with itself, minutes earlier, and finds a still
person through the breathing rhythm, which does not depend on those levels at all.

## Through the wall

With the boards in my room, I walked around in the kitchen behind the wall with the door. The dashboard
noticed someone in 54% of the moments I was walking there, and in none of the moments I stood still there.
In this test, movement showed through the wall and breathing did not. It ran with an earlier presence rule,
before the switch to the current default.

## Hardware needed

<p align="center">
  <img src="docs/hardware/board-1.jpg" alt="An ESP32-S3-N16R8 board powered over USB-C" height="190">
  <img src="docs/hardware/board-2.jpg" alt="The other ESP32-S3 board in place on a ledge against the wall" height="190">
  <img src="docs/hardware/router.jpg" alt="The home router, a D-Link 4G/5G box" height="190">
</p>

<p align="center"><sub>The whole setup: two ESP32-S3 boards and the home router. Nothing is worn, and there is no
camera.</sub></p>

| Item | How many | Notes |
|---|---|---|
| ESP32-S3 board | 2 | mine are ESP32-S3-N16R8 dev boards; any ESP32-S3 with at least 8 MB of flash runs the firmware. A third one is the next step (below) |
| USB-C cable and a stable 5 V charger, or a power bank | 1 per board | one board restarted again and again on a weak charger (the log says "Brownout detector was triggered"); a better charger and cable fixed it, and the dashboard now warns when a board keeps restarting |
| The home router | 1 | the one already there (a D-Link 4G/5G box here), nothing installed on it. Set it to a fixed 2.4 GHz channel (11 here), because the boards only do 2.4 GHz |
| A laptop on the same network | 1 | runs the hub and the dashboard (Python 3.11, Windows here), and flashes the boards once over USB |

## Placement

The three radios should form a triangle around where people actually are, so the paths cross the room. In
my 3.1 by 3.6 m bedroom the router sits on one bed, board 1 on the other bed and board 2 above the desk.

## Stack

| Part | What |
|---|---|
| Board firmware | RuView `esp32-csi-node` v0.8.8 with the wifi-sensing-kit patch, built with ESP-IDF v5.4.5 |
| Transport | binary CSI frames over UDP port 5005, plus a status packet per board every second |
| Backend | Python 3.11, NumPy, scikit-learn; the HTTP server and Server-Sent Events use only the standard library |
| Signal processing | per-frame gain normalisation, rolling per-path statistics, PCA plus FFT for the breathing share |
| Models | ExtraTrees (with a k-nearest-neighbours baseline), trained on one round and scored on the next |
| Frontend | three.js r170 and plain JavaScript modules, no build step |
| Tests | pytest, 51 tests |
| Windows tooling | `firmware_win/` wraps the kit's build and flash steps for Windows |

## Run it

You need the two boards flashed once, then only the laptop.

```bash
git clone https://github.com/anascherif/xvision
cd xvision
git clone https://github.com/andrisgauracs/wifi-sensing-kit      # tested at commit 7fb77fc
python -m venv .venv
.venv/Scripts/activate                   # on Linux and macOS: source .venv/bin/activate
pip install -r wifi-sensing-kit/requirements.txt -r requirements.txt
cp wifi-sensing-kit/config.example.yaml wifi-sensing-kit/config.yaml
```

Fill in `wifi-sensing-kit/config.yaml`: your 2.4 GHz network name, the file holding its password, the
boards' MAC addresses, the router's MAC address and the room size. The comments in that file say how to
find each one. It stays on your machine: the kit's folder is not part of this repository.

Build and flash on Windows. ESP-IDF 5.4 must be installed in a path without spaces: set
`firmware.idf_path` in the config, and `IDF_TOOLS_PATH` if its tools are not in `C:\esp\.espressif`.

```bash
python firmware_win/build_win.py
python firmware_win/flash_win.py
```

On Linux and macOS, use the kit's own `firmware/build.py`. I have only tested all of this on Windows 11.

Then start the dashboard and open http://127.0.0.1:8932:

```bash
python app/server.py                       # live, from the boards
python app/server.py --demo                # a synthetic person, no boards needed
python app/server.py --tour                # the simulated tour from the GIF above, no boards needed
python app/server.py --replay data/raw/0046-*.npz data/raw/0049-*.npz   # your own recordings, in real time
```

Record your own rounds on http://127.0.0.1:8932/train.html, then check them:

```bash
python tools/evaluate.py "data/raw/*round4*"   # the default mode, played back through the server code
python tools/rebuild.py                        # retrain the optional models from data/raw (server stopped)
python -m pytest tests -q
```

## Project layout

```
app/
  hub.py          CSI frame parsing, subcarrier maps, per-path history, board restart watch
  live_rule.py    the default mode: quiet level per path, moving / keeping still / empty, the hold
  breathing.py    breathing-band share and the experimental breathing rate
  features.py     window features for the trained models
  models.py       ExtraTrees and kNN, trained on one round and scored on the next
  trainer.py      live windows during recordings, training, estimates with hysteresis
  recorder.py     saves every labelled recording to data/raw
  replay.py       plays recordings back through the hub
  tour.py         the simulated tour: a scripted person and a synthetic signal
  server.py       HTTP, Server-Sent Events, --demo and --replay
  web/            3D dashboard and training page (three.js)
firmware_win/     Windows build and flash wrappers for the kit
tools/            evaluate.py, rebuild.py, udp_count.py
tests/            pytest
docs/             banner, tour GIF, hardware photos, architecture diagram (GraphViz source included)
```

## Limits

- One person. Two people look like one.
- It knows which path sees the person most, not their coordinates.
- Leaving the room takes about 16 seconds to show as empty.
- Fidgeting counts as moving, and slow exercises like squatting can show as keeping still.
- Everything here was measured in one room on one evening with two borrowed boards: four rounds, 54
  recordings. Another room will need its own placement, and its own numbers.

## Next: a third board

Two boards and the router give four paths. A third ESP32-S3 would give nine: three from the router and six
between the boards. I would put it in the corner by the door, the only corner of my room without a radio,
so the paths form a closed shape around the room instead of a triangle, cross the middle in more
directions, and reach towards the kitchen. That is what I expect it to improve, not something I have
measured yet:

- where the person is: each spot would be crossed by more paths, so the spot model has more to tell
  spots apart with
- robustness: when one path drifts after a restart, the others still carry the signal
- the next room: a board near the door would hear movement behind that wall better

A third board will not fix the drift after a restart on its own. For that, the next step is a one-minute
empty-room recording after every restart, so the trained models can be calibrated to the new levels.

## Credits

- I. Ahmad, A. Ullah and W. Choi, "[WiFi-Based Human Sensing With Deep Learning: Recent Advances, Challenges,
  and Opportunities](https://ieeexplore.ieee.org/document/10552143)", IEEE Open Journal of the Communications
  Society, 2024, pp. 3595-3623, doi: 10.1109/OJCOMS.2024.3411529: background reading on WiFi human sensing
- [three.js](https://threejs.org) (MIT), vendored in `app/web/vendor/`
- [ESP-IDF](https://github.com/espressif/esp-idf) by Espressif (Apache-2.0), used to build the firmware

## License

MIT, see [LICENSE](LICENSE).
