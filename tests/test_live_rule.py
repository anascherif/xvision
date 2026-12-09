import pytest

from app.live_rule import MIN_QUIET_SAMPLES, MOVE_RATIO, QUIET_SECS, RoomState, decide_state


def stats(**motion):
    return {k.replace("_", ">"): {"alive": True, "motion": v} for k, v in motion.items()}


def learn(room, t0=0.0, n=MIN_QUIET_SAMPLES, level=0.03):
    for i in range(n):
        room.update(stats(R_1=level, R_2=level), t0 + i * 0.5)
    return t0 + n * 0.5


def test_paths_learn_their_quiet_level_then_report_movement_as_a_ratio():
    room = RoomState()
    t = learn(room)
    for i in range(3):
        ratios = room.update(stats(R_1=0.03 * MOVE_RATIO * 1.2, R_2=0.03), t + i * 0.5)
    assert ratios["R>1"] == pytest.approx(MOVE_RATIO * 1.2, rel=0.05)
    assert ratios["R>2"] == pytest.approx(1.0, rel=0.05)
    assert decide_state(ratios, rhythm=0.1)["state"] == "moving"


def test_a_noisier_path_needs_more_movement():
    room = RoomState()
    for i in range(MIN_QUIET_SAMPLES):
        room.update(stats(R_1=0.10, R_2=0.03), i * 0.5)
    for i in range(3):
        ratios = room.update(stats(R_1=0.15, R_2=0.03), 100 + i * 0.5)
    assert decide_state(ratios, rhythm=0.1)["state"] == "empty"


def test_still_needs_breathing_and_empty_needs_neither():
    calm = {"R>1": 1.1, "R>2": 0.9}
    assert decide_state(calm, rhythm=0.6)["state"] == "still"
    assert decide_state(calm, rhythm=0.6)["present"]
    assert decide_state(calm, rhythm=0.2)["state"] == "empty"
    assert not decide_state(calm, rhythm=None)["present"]


def test_before_the_quiet_level_is_known_only_breathing_counts():
    room = RoomState()
    ratios = room.update(stats(R_1=0.5), 0.0)
    assert ratios == {}
    assert decide_state(ratios, rhythm=0.1)["state"] == "learning"
    assert decide_state(ratios, rhythm=0.6)["state"] == "still"


def test_restarted_board_relearns_its_paths_and_old_samples_expire():
    room = RoomState()
    t = learn(room)
    room.reset_board(2)
    ratios = room.update(stats(R_1=0.03, R_2=0.03), t)
    assert "R>1" in ratios and "R>2" not in ratios
    room2 = RoomState()
    learn(room2, level=0.2)
    t2 = learn(room2, t0=QUIET_SECS + 100, level=0.03)
    assert room2.update(stats(R_1=0.03, R_2=0.03), t2)["R>1"] == pytest.approx(1.0, rel=0.05)


def test_empty_is_only_shown_after_a_few_quiet_seconds():
    from app.live_rule import EMPTY_HOLD_SECS, Hold
    hold = Hold()
    calm = {"R>1": 1.0}
    assert hold.apply(decide_state(calm, rhythm=0.6), now=0.0)["state"] == "still"
    held = hold.apply(decide_state(calm, rhythm=0.1), now=EMPTY_HOLD_SECS - 1)
    assert held["present"] and held["state"] == "still" and held["source"] == "held"
    assert hold.apply(decide_state(calm, rhythm=0.1), now=EMPTY_HOLD_SECS + 0.5)["state"] == "empty"
    assert Hold().apply(decide_state(calm, rhythm=0.1), now=0.0)["state"] == "empty"
