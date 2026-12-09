"""Plays recordings through the dashboard's own code at full speed and reports what it said, per true state.

  python tools/evaluate.py data/raw/*round4*
  python tools/evaluate.py --skip 10 data/raw/*round4*

The recordings of one session are played one after another, so the quiet level is learned the way it is live.
Each recording is scored from --skip seconds in: by default the dashboard's own delay, the 10 s breathing
window plus the 6 s empty hold, since until then it still shows the recording before.
"""
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "wifi-sensing-kit"))

import kitconfig  # noqa: E402
from app.breathing import SHARE_SECS  # noqa: E402
from app.live_rule import EMPTY_HOLD_SECS  # noqa: E402
from app.replay import load_frames, to_packet  # noqa: E402
from app.server import App  # noqa: E402

TICK = 0.5
DELAY = SHARE_SECS + EMPTY_HOLD_SECS
MOVING = {"walking", "jumping", "squatting", "waving"}
EMPTY = {"nobody", "empty"}
STATES = ("learning", "empty", "still", "moving")


def truth(label):
    return "empty" if label in EMPTY else "moving" if label in MOVING else "still"


def evaluate(paths, cfg, skip=DELAY):
    app = App(cfg, demo=True)
    macs = {"R": cfg["router_bssid"], **{str(b["id"]): b["mac"] for b in cfg["boards"]}}
    frames, spans = load_frames(paths)
    base, next_tick, said = 1e9, TICK, {}

    def tick(t):
        app.tick(base + t)
        span = next((s for s in spans if s[0] <= t <= s[1]), None)
        if span and t - span[0] >= skip:
            said.setdefault(span[2], []).append(app.presence()["state"])

    for seq, (offset, link, amp) in enumerate(frames):
        while offset >= next_tick:
            tick(next_tick)
            next_tick += TICK
        app.hub.parse(to_packet(link, amp, macs, seq), base + offset)
    return said


def row(name, got):
    share = {s: got.count(s) / len(got) for s in STATES}
    return (f"{name:16}{len(got):>6}  " + "".join(f"{share[s]:>10.0%}" for s in STATES)
            + f"{share['still'] + share['moving']:>10.0%}")


def main():
    args = sys.argv[1:]
    skip = float(args.pop(args.index("--skip") + 1)) if "--skip" in args else DELAY
    args = [a for a in args if a != "--skip"]
    paths = sorted(p for arg in args for p in glob.glob(arg)) or sys.exit(__doc__)
    said = evaluate(paths, kitconfig.load(), skip)
    print(f"{len(paths)} recordings, a decision every {TICK} s, scored from {skip:.0f} s into each recording\n")
    print(f"{'really':16}{'n':>6}  " + "".join(f"{s:>10}" for s in STATES) + f"{'present':>10}")
    for want in ("empty", "still", "moving"):
        labels = sorted(label for label in said if truth(label) == want)
        if labels:
            print(row(want, [s for label in labels for s in said[label]]))
            for label in labels:
                print(row("  " + label, said[label]))


if __name__ == "__main__":
    main()
