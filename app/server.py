"""Live WiFi sensing server: UDP CSI in, 3D dashboard + training pages out.

  python app/server.py           # real boards
  python app/server.py --demo    # synthetic person walking between spots, no boards needed
  python app/server.py --replay data/raw/0046-*.npz data/raw/0049-*.npz   # recordings played back in real time
  python app/server.py --tour    # a scripted person through every activity, zone and the next room (simulation)

Dashboard: http://127.0.0.1:8932
"""
import json
import os
import socket
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.path.join(ROOT, "wifi-sensing-kit")
sys.path.insert(0, ROOT)
sys.path.insert(0, KIT)

from app.breathing import breathing_bpm  # noqa: E402
from app.hub import Hub, make_packet  # noqa: E402
from app.models import TrainError  # noqa: E402
from app.recorder import RawRecorder  # noqa: E402
from app.replay import load_frames, to_packet  # noqa: E402
from app.tour import KITCHEN, seg_dist, signal, tour_at  # noqa: E402
from app.live_rule import MOVE_RATIO  # noqa: E402
from app.trainer import Trainer  # noqa: E402
from app.breathing import SHARE_SECS, breathing_share  # noqa: E402
from app.live_rule import Hold, RoomState, decide_state  # noqa: E402

WEB = os.path.join(ROOT, "app", "web")
DATA = os.path.join(ROOT, "data")
LAYOUT = os.path.join(DATA, "layout.json")
LIVE_LOG = os.path.join(DATA, "live-log.jsonl")


# an hour after training the spot model scored 0.34 on a new round: below this its guesses are hidden
SPOT_MIN_SCORE = 0.7


def shown_spot(spot, presence, score):
    # the spot model only ever saw a person keeping still at each spot; walking anywhere reads as the busiest spot
    if not spot or not presence["still"] or score is None or score < SPOT_MIN_SCORE:
        return None
    return spot


def default_layout(w, l):
    """The user's room seen from the door (front wall, z=0), looking in. Looking along +z, +x is on
    the left, so the left wall is x=w: desk next to the door, the user's bed in front of the desk,
    the window on that wall next to the bed, the other bed in front of the door."""
    return {
        "router": [w / 2, -1.2],
        "boards": {"1": [w - 0.15, l - 0.25], "2": [0.1, 0.8]},
        "spots": {"the desk": [w - 0.5, 0.9], "my bed": [w - 0.55, l - 1.0], "the other bed": [0.5, l - 1.0],
                  "the door": [0.5, 0.4], "the middle": [w / 2, l / 2]},
        "furniture": [
            {"name": "desk", "x": w - 1.2, "z": 0.0, "w": 1.2, "d": 0.6, "h": 0.75},
            {"name": "my bed", "x": w - 1.0, "z": l - 1.95, "w": 0.95, "d": 1.9, "h": 0.5},
            {"name": "other bed", "x": 0.05, "z": l - 1.95, "w": 0.95, "d": 1.9, "h": 0.5},
        ],
        "door": {"x": 0.15, "w": 0.85},
        "window": {"z": l - 1.4, "w": 1.0},
    }


class App:
    def __init__(self, cfg, demo=False, replay=False, tour=False):
        self.cfg = cfg
        self.demo = demo
        self.replay = replay
        self.replay_label = None
        self.tour = tour
        self.tour_now = None
        self.room = {"width_m": float(cfg["room"]["width_m"]), "length_m": float(cfg["room"]["length_m"])}
        senders = {b["mac"]: str(b["id"]) for b in cfg["boards"]}
        senders[cfg["router_bssid"]] = "R"
        self.recorder = RawRecorder(os.path.join(DATA, "raw"))
        self.hub = Hub(senders, on_frame=self.recorder.on_frame)
        self.trainer = Trainer(self.hub, DATA)
        self.layout = self._read(LAYOUT) or default_layout(self.room["width_m"], self.room["length_m"])
        if tour and "next_room" not in self.layout:
            self.layout = {**self.layout, "next_room": KITCHEN}
        self.roomstate = RoomState()
        self.hold = Hold()
        self.current = decide_state({}, None)
        self.ratios = {}
        self.restarts_seen = {}
        self.est = {"activity": None, "spot": None}
        self.breath = None
        self.rhythm = None
        self.rhythm_links = {}
        self.last_log = 0.0
        self.lock = threading.Lock()

    @staticmethod
    def _read(path):
        try:
            with open(path) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def save_layout(self, layout):
        self.layout = layout
        with open(LAYOUT, "w") as f:
            json.dump(layout, f, indent=1)

    def overall_motion(self, stats):
        alive = [s["motion"] for s in stats.values() if s["alive"]]
        return float(np.mean(alive)) if alive else 0.0

    def tick(self, now):
        self.trainer.tick(now)
        for node, b in self.hub.boards.items():
            if b["restarts"] != self.restarts_seen.get(node, b["restarts"]):
                self.roomstate.reset_board(node)
            self.restarts_seen[node] = b["restarts"]
        self.ratios = self.roomstate.update(self.hub.link_stats(now), now)
        for kind in ("activity", "spot"):
            try:
                self.est[kind] = self.trainer.estimate(kind, now)
            except Exception as e:
                self.est[kind] = {"status": f"error: {e}"}
        shares = {}
        for key, s in self.hub.link_stats(now).items():
            if s["alive"]:
                A, t = self.hub.window(key, now, SHARE_SECS)
                v = breathing_share(A, t) if len(t) > 20 else None
                if v is not None:
                    shares[key] = v
        self.rhythm_links = shares
        self.rhythm = max(shares.values()) if shares else None
        self.current = self.hold.apply(decide_state(self.ratios, self.rhythm), now)
        if self.tour and self.tour_now:
            self.current = tour_presence(self.tour_now)
        if not (self.demo or self.replay or self.tour) and now - self.last_log >= 1.0:
            self.last_log = now
            self.log_line(now)

    def log_line(self, now):
        stats = self.hub.link_stats(now)
        brief = lambda e: {k: e.get(k) for k in ("label", "conf", "probs")} if e and e.get("status") == "ok" else None
        line = {"t": round(now, 2), "presence": self.presence(), "rhythm": self.rhythm,
                "activity": brief(self.est.get("activity")), "spot": brief(self.est.get("spot")),
                "links": {k: [round(s["motion"], 4), round(s["pps"])] for k, s in stats.items()},
                "recording": (self.trainer.rec or {}).get("label"),
                "boards": {n: [round(b["uptime"]), b["restarts"]] for n, b in self.hub.boards.items()}}
        with open(LIVE_LOG, "a") as f:
            f.write(json.dumps(line) + "\n")

    def breathing_tick(self, now):
        stats = self.hub.link_stats(now)
        alive = [k for k, s in stats.items() if s["alive"]]
        still = self.presence()["still"]
        if not alive or not still:
            self.breath = None
            return
        best = max(alive, key=lambda k: stats[k]["pps"])
        A, t = self.hub.window(best, now, 30.0)
        self.breath = breathing_bpm(A, t) if len(t) > 100 else None

    def rec(self, on, session="train", label="", kind="activity"):
        now = time.time()
        if not on:
            r = self.trainer.stop()
            path = self.recorder.stop(now)
            return {"ok": True, "saved": path, "windows": r["n"] if r else 0}
        err = self.trainer.start(session, label, kind, now)
        if err:
            return {"ok": False, "error": err}
        self.recorder.start(session, label, kind, now)
        return {"ok": True}

    def presence(self):
        return self.current

    def spot_xyz(self, spot):
        if not spot or spot.get("status") != "ok":
            return None
        probs = {k: v for k, v in spot["probs"].items() if k in self.layout["spots"]}
        if not probs or spot["label"] not in self.layout["spots"]:
            return None
        w = sum(probs.values())
        x = sum(self.layout["spots"][k][0] * p for k, p in probs.items()) / w
        z = sum(self.layout["spots"][k][1] * p for k, p in probs.items()) / w
        return [x, z]

    def state(self, now):
        stats = self.hub.link_stats(now)
        motion = self.overall_motion(stats)
        rec = self.trainer.rec
        presence = self.presence()
        spot_score = (self.trainer.scores().get("spot") or {}).get("acc_test")
        spot = shown_spot(self.est.get("spot"), presence, spot_score)
        return {
            "t": now, "demo": self.demo, "replay": self.replay_label, "tour": self.tour_now, "links": stats, "motion": motion, "banner": self.hub.banner(now),
            "presence": presence, "activity": self.est.get("activity"), "rhythm": self.rhythm, "rhythm_links": self.rhythm_links,
            "spot": {**spot, "xz": self.spot_xyz(spot)} if spot else None,
            "breathing_bpm": self.breath,
            "recording": {**rec, "elapsed": now - rec["t0"]} if rec else None,
            "counts": self.trainer.counts(), "scores": self.trainer.scores(), "ids": self.trainer.ids,
        }


# ------------------------------------------------------------------ demo: a fake person in the room
def tour_presence(truth):
    state = "moving" if truth["moving"] else "still" if truth["detected"] else "empty"
    return {"present": truth["detected"], "state": state, "moving": truth["moving"], "still": state == "still",
            "source": "simulated tour", "ratios": {}, "threshold": MOVE_RATIO}


def tour_loop(app):
    rng = np.random.default_rng(0)
    lay = app.layout
    pos = {"R": lay["router"], **lay["boards"]}
    macs = {"R": app.cfg["router_bssid"], **{str(b["id"]): b["mac"] for b in app.cfg["boards"]}}
    pairs = [("R", "1"), ("R", "2"), ("1", "2"), ("2", "1")]
    sig = {p: rng.normal(0, 1, 52) for p in pairs}
    base = {p: 20 + 3 * np.sin(np.arange(52) / (4 + i)) for i, p in enumerate(pairs)}
    seq, t0 = 0, time.time()
    while True:
        now = time.time()
        truth = tour_at(now - t0, lay)
        app.tour_now = truth
        for tx, rx in pairs:
            amp = signal(truth["xz"], truth["activity"], (pos[tx], pos[rx]), base[(tx, rx)], sig[(tx, rx)], now)
            app.hub.parse(make_packet(int(rx), macs[tx], np.clip(amp + rng.normal(0, 0.15, 52), 1, 60), seq), now)
        seq += 1
        time.sleep(0.02)


def demo_loop(app):
    rng = np.random.default_rng(0)
    lay = app.layout
    pos = {"R": lay["router"], **{k: v for k, v in lay["boards"].items()}}
    macs = {"R": app.cfg["router_bssid"], **{str(b["id"]): b["mac"] for b in app.cfg["boards"]}}
    pairs = [("R", "1"), ("R", "2"), ("1", "2"), ("2", "1")]
    signature = {p: rng.normal(0, 1, 52) for p in pairs}
    base = {p: 20 + 3 * np.sin(np.arange(52) / (4 + i)) for i, p in enumerate(pairs)}
    plan = [(name, xz) for name, xz in lay["spots"].items()] + [("out", None)]
    seq, t0 = 0, time.time()
    while True:
        now = time.time()
        phase = (now - t0) % (len(plan) * 12)
        i = int(phase // 12)
        name, target = plan[i]
        in_step = phase % 12
        walking = in_step < 4 and target is not None
        if target is None:
            person = None
        elif walking:
            prev = plan[i - 1][1] or [app.room["width_m"] - 0.5, 0.2]
            f = in_step / 4
            person = [prev[0] + (target[0] - prev[0]) * f, prev[1] + (target[1] - prev[1]) * f]
        else:
            person = target
        for tx, rx in pairs:
            amp = base[(tx, rx)].copy()
            if person is not None:
                eff = np.exp(-(seg_dist(person, pos[tx], pos[rx]) / 1.3) ** 2)
                amp += eff * 1.5 * signature[(tx, rx)] * np.cos(person[0] * 2 + person[1])
                if walking:
                    amp += eff * 7 * np.sin(2 * np.pi * 1.6 * now + np.arange(52) / 3)
                else:
                    amp += eff * 0.6 * np.sin(2 * np.pi * 0.25 * now)
            amp += rng.normal(0, 0.15, 52)
            app.hub.parse(make_packet(int(rx), macs[tx], np.clip(amp, 1, 60), seq), now)
        seq += 1
        time.sleep(0.02)


def replay_loop(app, paths):
    frames, spans = load_frames(paths)
    macs = {"R": app.cfg["router_bssid"], **{str(b["id"]): b["mac"] for b in app.cfg["boards"]}}
    while True:
        start = time.time()
        for seq, (offset, link, amp) in enumerate(frames):
            wait = start + offset - time.time()
            if wait > 0:
                time.sleep(wait)
            app.replay_label = next((label for a, b, label in spans if a <= offset <= b), app.replay_label)
            app.hub.parse(to_packet(link, amp, macs, seq), time.time())


# ------------------------------------------------------------------ loops + HTTP
def udp_loop(app, port):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 22)
    s.bind(("0.0.0.0", port))
    while True:
        d, _ = s.recvfrom(4096)
        try:
            app.hub.parse(d, time.time())
        except Exception as e:  # one malformed packet must not stop the listener
            print("parse error:", e, flush=True)


def tick_loop(app):
    n = 0
    while True:
        now = time.time()
        try:
            app.tick(now)
            if n % 4 == 0:
                app.breathing_tick(now)
        except Exception as e:
            print("tick error:", repr(e), flush=True)
        n += 1
        time.sleep(0.5)


def make_handler(app):
    class H(SimpleHTTPRequestHandler):
        extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript",
                          ".mjs": "text/javascript", ".wasm": "application/wasm"}

        def __init__(self, *a, **k):
            super().__init__(*a, directory=WEB, **k)

        def log_message(self, *a):
            pass

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def send_json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    while True:
                        self.wfile.write(f"data: {json.dumps(app.state(time.time()))}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(0.1)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
            if path == "/api/config":
                return self.send_json({"boards": [{"id": b["id"], "colour": b["colour"]} for b in app.cfg["boards"]],
                                       "room": app.room, "demo": app.demo, "tour": app.tour})
            if path == "/api/layout":
                return self.send_json(app.layout)
            return super().do_GET()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            path = urlparse(self.path).path
            if path == "/api/layout":
                app.save_layout(body)
                return self.send_json({"ok": True})
            if path == "/api/rec":
                r = app.rec(bool(body.get("on")), body.get("session", "train"), str(body.get("label", "")), body.get("kind", "activity"))
                return self.send_json(r, 200 if r["ok"] else 400)
            if path == "/api/train":
                try:
                    return self.send_json({"ok": True, "scores": app.trainer.train(body.get("kind", "activity"))})
                except TrainError as e:
                    return self.send_json({"ok": False, "error": str(e)}, 400)
            if path == "/api/clear":
                app.trainer.clear(body.get("kind"), body.get("label"))
                return self.send_json({"ok": True})
            return self.send_error(404)

    return H


def main():
    import kitconfig
    cfg = kitconfig.load()
    demo = "--demo" in sys.argv
    replay = sys.argv[sys.argv.index("--replay") + 1:] if "--replay" in sys.argv else []
    tour = "--tour" in sys.argv
    app = App(cfg, demo=demo, replay=bool(replay), tour=tour)
    if tour:
        source, mode = threading.Thread(target=tour_loop, args=(app,), daemon=True), "TOUR: a simulated person"
    elif replay:
        source, mode = threading.Thread(target=replay_loop, args=(app, replay), daemon=True), f"REPLAY of {len(replay)} recordings"
    elif demo:
        source, mode = threading.Thread(target=demo_loop, args=(app,), daemon=True), "DEMO mode"
    else:
        source = threading.Thread(target=udp_loop, args=(app, int(cfg["host"]["udp_port"])), daemon=True)
        mode = f"listening for boards on UDP {cfg['host']['udp_port']}"
    source.start()
    threading.Thread(target=tick_loop, args=(app,), daemon=True).start()
    port = int(cfg["host"]["http_port"])
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
    print(f"{mode} · open http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
