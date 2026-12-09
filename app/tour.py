"""A scripted person for `python app/server.py --tour`: every activity, every zone, then the kitchen behind the
door wall. It drives the dashboard with a known truth and a synthetic signal, so it shows what each view looks
like. Nothing in it is a measurement.
"""
import numpy as np

KITCHEN = {"name": "kitchen", "x": -0.2, "z": -2.0, "w": 2.5, "d": 1.85}
MOVING = {"walking", "jumping", "squatting", "waving"}
FOLLOW = "The glow follows the paths they cross."
BREATH = "Keeping still: found by the breathing rhythm."
EMPTY = "No movement and no breathing rhythm on any signal path."

# (activity, zone, seconds, points walked through, (headline, subline))
STEPS = (
    ("nobody", None, 4, [], ("The room is empty", EMPTY)),
    ("walking", "kitchen", 5, ["kitchen far", "kitchen door"],
     ("Someone is walking in the kitchen", "Behind the wall. Walking there still reaches the paths near the door.")),
    ("walking", "the door", 2, ["kitchen door", "the door"], ("Someone is coming in", "Through the door.")),
    ("walking", "the desk", 3, ["the door", "the desk"], ("Someone is walking to the desk", FOLLOW)),
    ("sitting", "the desk", 8, ["the desk"], ("Someone is sitting at the desk", BREATH)),
    ("standing", "the desk", 3, ["the desk"], ("Someone is standing at the desk", "Small sways, no steps.")),
    ("walking", "my bed", 3, ["the desk", "my bed"], ("Someone is walking to my bed", FOLLOW)),
    ("lying", "my bed", 8, ["my bed"], ("Someone is lying on my bed", BREATH)),
    ("walking", "the middle", 3, ["my bed", "the middle"], ("Someone is walking to the middle", FOLLOW)),
    ("jumping", "the middle", 5, ["the middle"], ("Someone is jumping in the middle", "Strong, fast changes on every path.")),
    ("squatting", "the middle", 5, ["the middle"], ("Someone is squatting in the middle", "Slow, deep changes.")),
    ("waving", "the middle", 5, ["the middle"], ("Someone is waving in the middle", "Only the arms move: small, quick changes.")),
    ("walking", "the other bed", 3, ["the middle", "the other bed"], ("Someone is walking to the other bed", FOLLOW)),
    ("sitting", "the other bed", 6, ["the other bed"], ("Someone is sitting on the other bed", BREATH)),
    ("walking", "the door", 3, ["the other bed", "the door"], ("Someone is walking to the door", FOLLOW)),
    ("walking", "kitchen", 2, ["the door", "kitchen door"], ("Someone is leaving the room", "Through the door, into the kitchen.")),
    ("walking", "kitchen", 5, ["kitchen door", "kitchen middle"],
     ("Someone is walking in the kitchen", "Behind the wall. In my test, walking there showed about half the time.")),
    ("standing", "kitchen", 6, ["kitchen middle"],
     ("The room is empty", "Someone is keeping still in the kitchen, but breathing does not show through the wall.")),
    ("nobody", None, 3, [], ("The room is empty", EMPTY)),
)
TOTAL = sum(s[2] for s in STEPS)

# (Hz, strength) of what each activity does to a path near it
RHYTHM = {"walking": (1.6, 7.0), "jumping": (2.2, 9.0), "squatting": (0.5, 6.0), "waving": (1.3, 3.5)}
BREATH_HZ = 0.25
# in the kitchen test, movement behind the wall showed about half the time: the wall damps the effect
WALL = 0.45


def points(layout):
    door_x = layout["door"]["x"] + layout["door"]["w"] / 2
    k = layout.get("next_room", KITCHEN)
    return {**layout["spots"], "kitchen far": [k["x"] + k["w"] - 0.7, k["z"] + 0.6], "kitchen door": [door_x, -0.7],
            "kitchen middle": [k["x"] + k["w"] / 2 + 0.2, k["z"] + k["d"] / 2]}


def tour_at(t: float, layout: dict) -> dict:
    t %= TOTAL
    for i, (activity, zone, secs, path, (headline, subline)) in enumerate(STEPS):
        if t < secs or i == len(STEPS) - 1:
            break
        t -= secs
    xz = None
    if path:
        pts = [points(layout)[p] for p in path]
        u = min(1.0, t / secs) if len(pts) > 1 else 0.0
        u = u * u * (3 - 2 * u)
        a, b = pts[0], pts[-1]
        xz = [round(a[0] + (b[0] - a[0]) * u, 4), round(a[1] + (b[1] - a[1]) * u, 4)]
    detected = activity != "nobody" and (zone != "kitchen" or activity in MOVING)
    return {"step": i + 1, "of": len(STEPS), "activity": activity, "zone": zone, "xz": xz, "detected": detected,
            "moving": detected and activity in MOVING, "headline": headline, "subline": subline}


def seg_dist(p, a, b):
    p, a, b = map(np.asarray, (p, a, b))
    ab = b - a
    u = np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + u * ab)))


def signal(xz, activity, path, base, sig, t):
    """Synthetic amplitudes of one path while the person does `activity` at `xz`."""
    amp = base.copy()
    if xz is None or activity == "nobody":
        return amp
    eff = np.exp(-(seg_dist(xz, *path) / 1.3) ** 2) * (WALL if xz[1] < 0 else 1.0)
    k = np.arange(len(base))
    amp += eff * 1.5 * sig * np.cos(xz[0] * 2 + xz[1])
    if activity in RHYTHM:
        hz, strength = RHYTHM[activity]
        amp += eff * strength * np.sin(2 * np.pi * hz * t + k / 3)
    else:
        amp += eff * 0.6 * np.sin(2 * np.pi * BREATH_HZ * t)
        if activity == "standing":
            amp += eff * 0.4 * np.sin(2 * np.pi * 0.35 * t + k / 5)
    return amp
