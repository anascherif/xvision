import numpy as np
import pytest

from app.tour import KITCHEN, STEPS, TOTAL, signal, tour_at

LAYOUT = {
    "router": [2.6, 3.3], "boards": {"1": [0.5, 3.3], "2": [2.9, 0.3]},
    "spots": {"the desk": [2.6, 0.9], "my bed": [2.55, 2.6], "the other bed": [0.5, 2.6],
              "the door": [0.5, 0.4], "the middle": [1.55, 1.8]},
    "door": {"x": 0.15, "w": 0.85},
}


def starts():
    t, out = 0.0, []
    for step in STEPS:
        out.append(t)
        t += step[2]
    return out


def test_the_tour_shows_every_activity_and_every_zone():
    assert {s[0] for s in STEPS} == {"nobody", "walking", "standing", "sitting", "lying", "jumping", "squatting", "waving"}
    assert {s[1] for s in STEPS if s[1]} == set(LAYOUT["spots"]) | {"kitchen"}
    assert TOTAL == sum(s[2] for s in STEPS)


def test_the_person_never_jumps_from_one_place_to_another():
    for t in np.arange(0.0, TOTAL, 0.05):
        a, b = tour_at(t, LAYOUT), tour_at(t + 0.05, LAYOUT)
        if a["xz"] and b["xz"]:
            assert np.hypot(a["xz"][0] - b["xz"][0], a["xz"][1] - b["xz"][1]) < 0.1


def test_walking_ends_where_the_next_activity_happens():
    i = next(i for i, s in enumerate(STEPS) if s[0] == "sitting")
    end_of_walk = tour_at(starts()[i] - 1e-6, LAYOUT)["xz"]
    assert end_of_walk == pytest.approx(LAYOUT["spots"]["the desk"], abs=1e-3)


def test_in_the_kitchen_walking_shows_and_keeping_still_does_not():
    for i, (activity, zone, secs, _, _) in enumerate(STEPS):
        now = tour_at(starts()[i] + secs / 2, LAYOUT)
        if zone == "kitchen":
            assert now["detected"] == (activity == "walking")
            assert now["xz"][1] < 0
        if activity == "nobody":
            assert not now["detected"] and now["xz"] is None


def test_the_tour_loops():
    assert tour_at(1.0, LAYOUT) == tour_at(TOTAL + 1.0, LAYOUT)


def test_walking_moves_a_nearby_path_more_than_sitting_and_the_wall_damps_it():
    rng = np.random.default_rng(0)
    base, sig = np.full(52, 20.0), rng.normal(0, 1, 52)
    path = ([0.0, 1.0], [3.0, 1.0])
    spread = lambda xz, activity: np.mean(np.std([signal(xz, activity, path, base, sig, t) for t in np.arange(0, 2, 0.04)], axis=0))
    assert spread([1.5, 1.0], "walking") > 5 * spread([1.5, 1.0], "sitting")
    assert spread([1.5, -1.2], "walking") < spread([1.5, 1.0], "walking")
    assert KITCHEN["z"] < 0
