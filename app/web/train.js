const $ = (s) => document.querySelector(s);
const layout = await (await fetch("/api/layout")).json();

const SPOTS = [
  ...Object.keys(layout.spots).map((name) => ({ kind: "spot", label: name, name: `At ${name}`, secs: 20, lead: 5, go: `Stay at ${name}` })),
  { kind: "spot", label: "empty", name: "Nobody in the room", secs: 20, lead: 12, go: "Leave the room and close the door" },
];
const ACTS = [
  { label: "nobody", name: "Nobody in the room", secs: 40, lead: 12, go: "Leave the room and close the door" },
  { label: "standing", name: "Standing", secs: 25, lead: 4, go: "Stand still anywhere" },
  { label: "walking", name: "Walking", secs: 30, lead: 4, go: "Walk around the room at a normal pace" },
  { label: "sitting", name: "Sitting", secs: 30, lead: 4, go: "Sit at the desk or on a bed as you normally do (typing is fine)" },
  { label: "lying", name: "Lying down", secs: 30, lead: 6, go: "Lie on your bed and relax" },
  { label: "squatting", name: "Squatting", secs: 30, lead: 4, go: "Do slow squats" },
  { label: "jumping", name: "Jumping", secs: 25, lead: 4, go: "Jump on the spot" },
  { label: "waving", name: "Waving", secs: 30, lead: 4, go: "Stand and wave both arms" },
].map((a) => ({ kind: "activity", ...a }));

const ROUND_NAME = { train: "round 1", test: "round 2", round3: "round 3", round4: "round 4" };
const round = () => document.querySelector("input[name=round]:checked").value;
let state = null, busy = null;

function stepRow(step) {
  const row = document.createElement("div");
  row.className = "step";
  row.innerHTML = `<span>${step.name}</span><span class="count" data-kind="${step.kind}" data-label="${step.label}">0 saved</span><button type="button">Record</button>`;
  row.querySelector("button").addEventListener("click", () => run(step));
  return row;
}
SPOTS.forEach((s) => $("#spots").append(stepRow(s)));
ACTS.forEach((s) => $("#acts").append(stepRow(s)));

/* a short tone at start and end: you are across the room, not looking at the screen */
const audio = new AudioContext();
function beep(freq, ms) {
  const o = audio.createOscillator(), g = audio.createGain();
  o.frequency.value = freq; o.connect(g); g.connect(audio.destination);
  g.gain.setValueAtTime(0.15, audio.currentTime); g.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + ms / 1000);
  o.start(); o.stop(audio.currentTime + ms / 1000);
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const post = async (url, body) => {
  const r = await fetch(url, { method: "POST", body: JSON.stringify(body) });
  return r.json();
};

async function run(step) {
  if (busy) return;
  audio.resume();
  busy = { cancelled: false };
  document.querySelectorAll(".step button, .train-btn").forEach((b) => (b.disabled = true));
  $("#stop").hidden = false;
  const now = $("#now");
  try {
    for (let s = step.lead; s > 0 && !busy.cancelled; s--) {
      $("#now-what").textContent = `Get ready: ${step.go.toLowerCase()}`;
      $("#now-time").textContent = `Starts in ${s} s`;
      if (s <= 3) beep(660, 80);
      await sleep(1000);
    }
    if (busy.cancelled) return;
    const r = await post("/api/rec", { on: true, session: round(), label: step.label, kind: step.kind });
    if (!r.ok) { $("#now-what").textContent = "Could not start recording"; $("#now-time").textContent = r.error; return; }
    beep(990, 250);
    now.classList.add("live");
    for (let s = step.secs; s > 0 && !busy.cancelled; s--) {
      $("#now-what").textContent = step.go;
      $("#now-time").textContent = `Recording, ${s} s left (${ROUND_NAME[round()]})`;
      await sleep(1000);
    }
    const done = await post("/api/rec", { on: false });
    beep(440, 400);
    $("#now-what").textContent = busy.cancelled ? "Stopped. What was recorded is kept." : `Saved ${done.windows} windows for ${step.name.toLowerCase()}.`;
    $("#now-time").textContent = "";
  } finally {
    now.classList.remove("live");
    $("#stop").hidden = true;
    busy = null;
    document.querySelectorAll(".step button, .train-btn").forEach((b) => (b.disabled = false));
  }
}
$("#stop").addEventListener("click", () => { if (busy) busy.cancelled = true; });

const pct = (v) => `${Math.round(v * 100)}%`;
document.querySelectorAll(".train-btn").forEach((btn) => btn.addEventListener("click", async () => {
  const kind = btn.dataset.kind, out = $(`#result-${kind}`);
  btn.disabled = true; out.textContent = "Training…";
  const r = await post("/api/train", { kind });
  btn.disabled = false;
  if (!r.ok) { out.innerHTML = `<p class="err">${r.error}</p>`; return; }
  const s = r.scores, labels = Object.keys(s.confusion);
  const cols = [...new Set(labels.concat(Object.keys(Object.values(s.confusion)[0] || {})))];
  out.innerHTML = `<p><b>${pct(s.acc_test)}</b> right on ${ROUND_NAME[s.test_round] || "the latest round"} (${s.n_test} windows it never saw). The simple baseline gets ${pct(s.acc_test_knn)}.</p>
    <table><tr><th>Really</th>${cols.map((c) => `<th>said ${c}</th>`).join("")}</tr>
    ${labels.map((l) => `<tr><td>${l} (${pct(s.per_class[l])})</td>${cols.map((c) => `<td class="${c === l ? "hit" : ""}">${s.confusion[l][c] || 0}</td>`).join("")}</tr>`).join("")}</table>`;
}));

for (const kind of ["spot", "activity"]) {
  const b = $(`#clear-${kind}`);
  let armed = false;
  b.addEventListener("click", async () => {
    if (!armed) { armed = true; b.textContent = "Click again to delete"; setTimeout(() => { armed = false; b.textContent = `Delete ${kind} recordings`; }, 4000); return; }
    armed = false;
    await post("/api/clear", { kind });
    b.textContent = `Deleted ${kind} recordings`;
  });
}

new EventSource("/stream").onmessage = (ev) => {
  state = JSON.parse(ev.data);
  $("#banner").hidden = !state.banner; $("#banner").textContent = state.banner || "";
  const sess = round();
  document.querySelectorAll(".count").forEach((el) => {
    const n = state.counts?.[el.dataset.kind]?.[sess]?.[el.dataset.label] || 0;
    el.textContent = `${n} saved`; el.classList.toggle("ok", n >= 10);
  });
};
