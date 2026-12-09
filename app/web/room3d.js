import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { CSS2DRenderer, CSS2DObject } from "./vendor/CSS2DRenderer.js";

const C = {
  paper: 0x0f2b4c, deep: 0x0a2039, line: 0xd4e6f7, dim: 0x8fb0cf, grid: 0x2e5a86,
  signal: 0xf2a93b, body: 0xffe3b8, alert: 0xe57373,
};
const LED = { red: 0xe5484d, green: 0x3dbe8b, blue: 0x4c8dff, yellow: 0xf5d547, magenta: 0xd25fd2, cyan: 0x4fd1d9, white: 0xffffff };
const WALL_H = 2.5, DEVICE_Y = 1.1;
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
const $ = (s) => document.querySelector(s);

const cfg = await (await fetch("/api/config")).json();
let layout = await (await fetch("/api/layout")).json();
const W = cfg.room.width_m, L = cfg.room.length_m;
const colourOf = Object.fromEntries(cfg.boards.map((b) => [String(b.id), b.colour]));
$("#tb-size").textContent = `${W.toFixed(2)} × ${L.toFixed(2)} m`;

/* ---------- renderer, camera, controls ---------- */
const host = $("#scene");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
host.appendChild(renderer.domElement);
const labels = new CSS2DRenderer({ element: $("#labels") });
const scene = new THREE.Scene();
scene.background = new THREE.Color(C.deep);
const camera = new THREE.PerspectiveCamera(42, 1, 0.05, 100);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.49;
// standing behind the door wall (z < 0) looking in: +x is on screen-left, as in the user's description
const home = () => {
  if (cfg.tour) { camera.position.set(-5.9, 8.6, 0.0); controls.target.set(W / 2 + 0.1, -1.7, 0.45); }
  else { camera.position.set(W / 2 - 2.2, 5.4, -3.6); controls.target.set(W / 2, 0.5, L / 2); }
  controls.update();
};
home();
function resize() {
  const w = innerWidth, h = innerHeight;
  renderer.setSize(w, h); labels.setSize(w, h);
  camera.aspect = w / h; camera.updateProjectionMatrix();
}
addEventListener("resize", resize); resize();

const lineMat = (color, opacity = 1) => new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity });
const tag = (text, cls = "") => { const d = document.createElement("div"); d.className = `tag ${cls}`; d.textContent = text; return new CSS2DObject(d); };
const at = (xz, y = 0) => new THREE.Vector3(xz[0], y, xz[1]);

/* ---------- the room, drawn like a cyanotype plan ---------- */
const floor = new THREE.Mesh(new THREE.PlaneGeometry(W, L), new THREE.MeshBasicMaterial({ color: C.paper }));
floor.rotation.x = -Math.PI / 2; floor.position.set(W / 2, 0, L / 2);
scene.add(floor);
const pickPlane = new THREE.Mesh(new THREE.PlaneGeometry(60, 60), new THREE.MeshBasicMaterial({ visible: false }));
pickPlane.rotation.x = -Math.PI / 2; scene.add(pickPlane);

const grid = [];
for (let x = 0; x <= W + 1e-6; x += 0.5) grid.push(x, 0.002, 0, x, 0.002, L);
for (let z = 0; z <= L + 1e-6; z += 0.5) grid.push(0, 0.002, z, W, 0.002, z);
const gridGeo = new THREE.BufferGeometry(); gridGeo.setAttribute("position", new THREE.Float32BufferAttribute(grid, 3));
scene.add(new THREE.LineSegments(gridGeo, lineMat(C.grid, 0.8)));

function outlineBox(x, z, w, d, h, color = C.line, opacity = 0.9) {
  const g = new THREE.Group();
  const box = new THREE.BoxGeometry(w, h, d);
  const fill = new THREE.Mesh(box, new THREE.MeshBasicMaterial({ color: C.line, transparent: true, opacity: 0.05, depthWrite: false }));
  const edges = new THREE.LineSegments(new THREE.EdgesGeometry(box), lineMat(color, opacity));
  g.add(fill, edges); g.position.set(x + w / 2, h / 2, z + d / 2);
  return g;
}

const roomGroup = new THREE.Group(); scene.add(roomGroup);
function drawRoom() {
  roomGroup.clear();
  roomGroup.add(outlineBox(0, 0, W, L, WALL_H, C.line, 0.55));
  for (const [side, rot, pos] of [["back", 0, [W / 2, WALL_H / 2, L]], ["left", Math.PI / 2, [W, WALL_H / 2, L / 2]]]) {
    const wall = new THREE.Mesh(new THREE.PlaneGeometry(side === "back" ? W : L, WALL_H),
      new THREE.MeshBasicMaterial({ color: C.paper, transparent: true, opacity: 0.55, side: THREE.DoubleSide, depthWrite: false }));
    wall.rotation.y = rot; wall.position.set(...pos); roomGroup.add(wall);
  }
  for (const f of layout.furniture || []) {
    roomGroup.add(outlineBox(f.x, f.z, f.w, f.d, f.h, C.line, 0.85));
  }
  if (layout.door) {
    const d = layout.door, pts = [d.x, 0, 0, d.x, 2.05, 0, d.x, 2.05, 0, d.x + d.w, 2.05, 0, d.x + d.w, 2.05, 0, d.x + d.w, 0, 0];
    const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
    roomGroup.add(new THREE.LineSegments(g, lineMat(C.signal, 0.8)));
  }
  if (layout.next_room) {
    const n = layout.next_room, d = layout.door || { x: 0, w: 0 };
    const nFloor = new THREE.Mesh(new THREE.PlaneGeometry(n.w, n.d), new THREE.MeshBasicMaterial({ color: C.paper, transparent: true, opacity: 0.45 }));
    nFloor.rotation.x = -Math.PI / 2; nFloor.position.set(n.x + n.w / 2, 0, n.z + n.d / 2); roomGroup.add(nFloor);
    roomGroup.add(outlineBox(n.x, n.z, n.w, n.d, WALL_H, C.dim, 0.35));
    if (d.x > 0) roomGroup.add(outlineBox(0, -0.08, d.x, 0.08, WALL_H, C.line, 0.6));
    roomGroup.add(outlineBox(d.x + d.w, -0.08, W - d.x - d.w, 0.08, WALL_H, C.line, 0.6));
    const t = tag(`${n.name}, the next room`, "spot"); t.position.set(n.x + n.w / 2, 0.12, n.z + 0.35); roomGroup.add(t);
  }
  if (layout.window) {
    const w = layout.window;
    const g = new THREE.EdgesGeometry(new THREE.PlaneGeometry(w.w, 1.2));
    const win = new THREE.LineSegments(g, lineMat(C.line, 0.9));
    win.rotation.y = Math.PI / 2; win.position.set(W - 0.005, 1.5, w.z + w.w / 2); roomGroup.add(win);
    const t = tag("window", "spot"); t.position.set(W, 2.25, w.z + w.w / 2); roomGroup.add(t);
  }
}
drawRoom();
$("#sim").hidden = !cfg.tour;

/* ---------- devices and spots (draggable in edit mode) ---------- */
const draggables = [];
const devices = {};
function makeDevice(key, xz) {
  const isRouter = key === "R";
  const colour = isRouter ? C.line : LED[colourOf[key]] ?? C.line;
  const g = new THREE.Group();
  const body = isRouter
    ? new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.11, 0.26, 20), new THREE.MeshBasicMaterial({ color: C.line }))
    : new THREE.Mesh(new THREE.BoxGeometry(0.07, 0.025, 0.05), new THREE.MeshBasicMaterial({ color: colour }));
  const halo = new THREE.Mesh(new THREE.SphereGeometry(isRouter ? 0.2 : 0.12, 20, 12),
    new THREE.MeshBasicMaterial({ color: colour, transparent: true, opacity: 0.18, depthWrite: false }));
  const stem = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, -DEVICE_Y, 0)]),
    new THREE.LineDashedMaterial({ color: C.dim, dashSize: 0.06, gapSize: 0.05 }));
  stem.computeLineDistances();
  const t = tag(isRouter ? "Router" : `Board ${key}`); t.position.set(0, 0.28, 0);
  g.add(body, halo, stem, t);
  g.position.copy(at(xz, DEVICE_Y));
  g.userData = { kind: "device", key };
  scene.add(g); draggables.push(g); devices[key] = g;
}
makeDevice("R", layout.router);
for (const [k, xz] of Object.entries(layout.boards)) makeDevice(k, xz);

const spotMarks = {};
for (const [name, xz] of Object.entries(layout.spots || {})) {
  const g = new THREE.Group();
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.16, 0.18, 40), new THREE.MeshBasicMaterial({ color: C.dim, side: THREE.DoubleSide, transparent: true, opacity: 0.8 }));
  ring.rotation.x = -Math.PI / 2;
  const t = tag(name, "spot"); t.position.set(0, 0.12, 0);
  g.add(ring, t); g.position.copy(at(xz, 0.01));
  g.userData = { kind: "spot", key: name };
  scene.add(g); draggables.push(g); spotMarks[name] = g;
}

/* ---------- links: beams between devices, brighter and warmer with movement ---------- */
const links = {};
const pulseGeo = new THREE.SphereGeometry(0.03, 10, 8);
function linkEnds(key) {
  const [tx, rx] = key.split(">");
  if (!devices[tx] || !devices[rx]) return null;
  const off = tx > rx ? -0.05 : 0.05;
  return [devices[tx].position.clone().add(new THREE.Vector3(0, off, 0)), devices[rx].position.clone().add(new THREE.Vector3(0, off, 0))];
}
function ensureLink(key) {
  if (links[key]) return links[key];
  const beam = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1, 12, 1, true),
    new THREE.MeshBasicMaterial({ color: C.dim, transparent: true, opacity: 0.5, blending: THREE.AdditiveBlending, depthWrite: false }));
  const pulses = Array.from({ length: 6 }, (_, i) => {
    const m = new THREE.Mesh(pulseGeo, new THREE.MeshBasicMaterial({ color: C.signal, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }));
    m.userData.phase = i / 6; scene.add(m); return m;
  });
  scene.add(beam);
  return (links[key] = { beam, pulses, level: 0, alive: true });
}
function placeBeam(l, a, b, radius) {
  const mid = a.clone().add(b).multiplyScalar(0.5), dir = b.clone().sub(a), len = dir.length();
  l.beam.position.copy(mid);
  l.beam.scale.set(radius, len, radius);
  l.beam.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
}

/* ---------- the person: a column of light whose width is the model's uncertainty ---------- */
const person = new THREE.Group();
const glowTex = (() => {
  const c = document.createElement("canvas"); c.width = 4; c.height = 128;
  const g = c.getContext("2d"), grad = g.createLinearGradient(0, 128, 0, 0);
  grad.addColorStop(0, "rgba(255,227,184,0.9)"); grad.addColorStop(0.7, "rgba(255,227,184,0.25)"); grad.addColorStop(1, "rgba(255,227,184,0)");
  g.fillStyle = grad; g.fillRect(0, 0, 4, 128);
  return new THREE.CanvasTexture(c);
})();
const column = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1.8, 40, 1, true),
  new THREE.MeshBasicMaterial({ map: glowTex, transparent: true, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending }));
column.position.y = 0.9;
const core = new THREE.Mesh(new THREE.CapsuleGeometry(0.11, 1.1, 6, 16), new THREE.MeshBasicMaterial({ color: C.body, transparent: true, opacity: 0.85 }));
core.position.y = 0.75;
const ripple = new THREE.Mesh(new THREE.RingGeometry(0.9, 1, 48), new THREE.MeshBasicMaterial({ color: C.body, transparent: true, side: THREE.DoubleSide, depthWrite: false }));
ripple.rotation.x = -Math.PI / 2; ripple.position.y = 0.012;
const personTag = tag("", "person"); personTag.position.set(0, 2.05, 0);
person.add(column, core, ripple, personTag);
person.visible = false;
scene.add(person);
const personTarget = new THREE.Vector3(W / 2, 0, L / 2);
let personRadius = 0.5;

// in the simulated tour: where the scripted person really is when the dashboard does not see them
const ghost = new THREE.Group();
const ghostBody = new THREE.Mesh(new THREE.CapsuleGeometry(0.13, 1.1, 4, 12), new THREE.MeshBasicMaterial({ color: C.dim, wireframe: true, transparent: true, opacity: 0.45 }));
ghostBody.position.y = 0.75;
const ghostTag = tag("not detected", "spot"); ghostTag.position.set(0, 1.75, 0);
ghost.add(ghostBody, ghostTag); ghost.visible = false; scene.add(ghost);
const ghostTarget = new THREE.Vector3();

/* ---------- edit layout: drag devices and spots on the floor ---------- */
let editing = false, dragging = null;
const ray = new THREE.Raycaster(), ptr = new THREE.Vector2();
$("#edit").addEventListener("click", (e) => {
  editing = !editing;
  e.currentTarget.setAttribute("aria-pressed", String(editing));
  $("#edit-hint").hidden = !editing;
});
$("#reset").addEventListener("click", home);
function hit(e, objects) {
  ptr.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
  ray.setFromCamera(ptr, camera);
  return ray.intersectObjects(objects, true)[0];
}
renderer.domElement.addEventListener("pointerdown", (e) => {
  if (!editing) return;
  const h = hit(e, draggables);
  if (!h) return;
  let o = h.object; while (o && !o.userData.kind) o = o.parent;
  dragging = o; controls.enabled = false;
});
addEventListener("pointermove", (e) => {
  if (!dragging) return;
  const h = hit(e, [pickPlane]);
  if (h) { dragging.position.x = +h.point.x.toFixed(2); dragging.position.z = +h.point.z.toFixed(2); }
});
addEventListener("pointerup", async () => {
  if (!dragging) return;
  const { kind, key } = dragging.userData, xz = [dragging.position.x, dragging.position.z];
  if (kind === "spot") layout.spots[key] = xz; else if (key === "R") layout.router = xz; else layout.boards[key] = xz;
  dragging = null; controls.enabled = true;
  await fetch("/api/layout", { method: "POST", body: JSON.stringify(layout) });
});

/* ---------- live state ---------- */
const MOTION_FULL = 0.15;
const trace = [];
const NAMES = { nobody: "nobody", empty: "nobody" };
const pct = (v) => `${Math.round(v * 100)}%`;
const LINK_NAME = (k) => k.split(">").map((x) => (x === "R" ? "Router" : `Board ${x}`)).join(" → ");

let state = null;
new EventSource("/stream").onmessage = (ev) => { state = JSON.parse(ev.data); render(); };

function render() {
  const s = state;
  const banner = $("#banner");
  banner.hidden = !s.banner; banner.textContent = s.banner || "";

  const head = $("#headline"), sub = $("#subline");
  const spot = s.spot && s.spot.status === "ok" ? s.spot : null;
  const tour = s.tour;
  const present = tour ? tour.detected : s.presence.present, st = s.presence.state;
  if (tour) {
    head.className = tour.detected ? "" : "empty"; head.textContent = tour.headline; sub.textContent = tour.subline;
  } else if (s.banner && !Object.keys(s.links).length) {
    head.className = "waiting"; head.textContent = "Waiting for the boards"; sub.textContent = s.banner;
  } else if (st === "learning") {
    head.className = "waiting"; head.textContent = "Learning the room";
    sub.textContent = "Each signal path is measuring its own quiet level. This takes about half a minute.";
  } else if (!present) {
    head.className = "empty"; head.textContent = "The room is empty";
    sub.textContent = "No movement and no breathing rhythm on any signal path.";
  } else {
    head.className = "";
    head.textContent = st === "moving" ? "Someone is moving" : "Someone is here, keeping still";
    sub.textContent = spot && !NAMES[spot.label] ? `Near ${spot.label}, ${pct(spot.conf)} sure.`
      : st === "moving" ? "The glow follows the path they disturb most."
      : "The glow marks the path where their breathing shows most.";
  }
  $("#breath").textContent = s.breathing_bpm ? `Breathing about ${Math.round(s.breathing_bpm)} per minute (experimental)` : "";

  trace.push(s.motion); if (trace.length > 300) trace.shift();
  drawTrace();

  const rows = Object.entries(s.links).map(([k, l]) =>
    `<div class="link-row ${l.alive ? "" : "dead"}"><span>${LINK_NAME(k)}</span><span class="bar"><i style="width:${Math.min(100, (l.motion / MOTION_FULL) * 100)}%"></i></span><span class="pps">${l.alive ? Math.round(l.pps) + "/s" : "silent"}</span></div>`);
  $("#tb-links").innerHTML = rows.join("") || "No signal paths yet.";
  const ratios = Object.values(s.presence.ratios || {});
  const now = ratios.length ? `Movement now: <b>${Math.max(...ratios).toFixed(1)}×</b> the quiet level (moving from ${s.presence.threshold}×).` : "Measuring each path's quiet level.";
  if (tour) $("#tb-model").innerHTML = `Simulated tour, step ${tour.step} of ${tour.of}: a scripted person and a synthetic signal. It shows the views; it measures nothing.`;
  else $("#tb-model").innerHTML = `No training needed: each path is compared with its own quiet level.<br>${now}${s.demo ? "<br>Demo data, no boards connected." : ""}${s.replay ? `<br>Replaying a real recording. The person was: <b>${s.replay}</b>.` : ""}`;

  for (const [k, l] of Object.entries(s.links)) {
    const link = ensureLink(k);
    link.alive = l.alive;
    link.target = Math.min(1, l.motion / MOTION_FULL);
  }

  for (const [name, g] of Object.entries(spotMarks)) {
    const on = tour && tour.detected && tour.zone === name;
    g.children[0].material.color.set(on ? C.signal : C.dim);
    g.children[1].element.classList.toggle("lit", !!on);
  }
  ghost.visible = !!(tour && tour.xz && !tour.detected);
  if (ghost.visible) ghostTarget.set(tour.xz[0], 0, tour.xz[1]);
  if (tour) {
    if (tour.xz) personTarget.set(tour.xz[0], 0, tour.xz[1]);
    if (present && !person.visible) person.position.copy(personTarget);
    person.visible = present;
    personRadius = 0.32;
    personTag.element.textContent = tour.activity;
    return;
  }
  person.visible = present;
  if (present) {
    let xz = spot && spot.xz;
    if (!xz) {
      const breath = s.presence.still ? Object.entries(s.rhythm_links || {}).sort((a, b) => b[1] - a[1]).map(([k]) => [k]) : [];
      const busiest = breath[0] || Object.entries(s.links).filter(([, l]) => l.alive).sort((a, b) => b[1].motion - a[1].motion)[0];
      const ends = busiest && linkEnds(busiest[0]);
      if (ends) xz = [(ends[0].x + ends[1].x) / 2, (ends[0].z + ends[1].z) / 2];
    }
    if (xz) personTarget.set(Math.min(W, Math.max(0, xz[0])), 0, Math.min(L, Math.max(0, xz[1])));
    const conf = spot ? spot.conf : 0.2;
    personRadius = 0.25 + (1 - conf) * 0.6;
    personTag.element.textContent = spot ? "here" : st === "moving" ? "moving near this path" : "keeping still near this path";
  }
}

function drawTrace() {
  const cv = $("#trace"), g = cv.getContext("2d"), w = cv.width, h = cv.height;
  g.clearRect(0, 0, w, h);
  g.strokeStyle = "rgba(143,176,207,0.35)"; g.lineWidth = 1;
  g.beginPath(); g.moveTo(0, h - 1); g.lineTo(w, h - 1); g.stroke();
  g.strokeStyle = "#f2a93b"; g.lineWidth = 3; g.beginPath();
  trace.forEach((v, i) => {
    const x = (i / 299) * w, y = h - 4 - Math.min(1, v / MOTION_FULL) * (h - 8);
    i ? g.lineTo(x, y) : g.moveTo(x, y);
  });
  g.stroke();
}

/* ---------- animation ---------- */
const dim = new THREE.Color(C.dim), warm = new THREE.Color(C.signal), deadC = new THREE.Color(C.alert);
const clock = new THREE.Clock();
renderer.setAnimationLoop(() => {
  const dt = Math.min(0.1, clock.getDelta()), t = clock.elapsedTime;
  for (const [k, l] of Object.entries(links)) {
    const ends = linkEnds(k);
    if (!ends) continue;
    l.level += ((l.target ?? 0) - l.level) * Math.min(1, dt * 4);
    placeBeam(l, ends[0], ends[1], l.alive ? 0.008 + l.level * 0.03 : 0.006);
    l.beam.material.color.copy(l.alive ? dim.clone().lerp(warm, l.level) : deadC);
    l.beam.material.opacity = l.alive ? 0.35 + l.level * 0.6 : 0.25;
    for (const p of l.pulses) {
      const u = reduceMotion ? p.userData.phase : (p.userData.phase + t * (0.25 + l.level * 0.9)) % 1;
      p.position.lerpVectors(ends[0], ends[1], u);
      p.material.opacity = l.alive ? l.level * 0.9 : 0;
    }
  }
  if (ghost.visible) ghost.position.lerp(ghostTarget, Math.min(1, dt * 4));
  if (person.visible) {
    person.position.lerp(personTarget, Math.min(1, dt * 2.5));
    column.scale.set(personRadius, 1, personRadius);
    const r = reduceMotion ? 0.5 : (t * 0.6) % 1;
    ripple.scale.setScalar(personRadius * (0.6 + r * 1.4));
    ripple.material.opacity = 0.5 * (1 - r);
  }
  controls.update();
  renderer.render(scene, camera);
  labels.render(scene, camera);
});
