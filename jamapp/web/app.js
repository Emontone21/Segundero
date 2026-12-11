"use strict";
const $ = (id) => document.getElementById(id);
const COLORS = ["#f2a33a", "#58c98b", "#5aa9f2", "#e06bd0", "#ef5d5d", "#c7d04a"];
const MAX_SLOTS = 6;
const esc = (t) => String(t).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

let ws = null, state = null, playing = false, engineWarning = null;
let slots = [], cursor = { x: 0.5, y: 0.5 };
let octave = 48;                     // nota más grave del piano en pantalla (C3)
const mine = new Set();              // notas apretadas desde esta ventana
let remote = new Set();              // notas que informa el servidor (incluye el teclado MIDI)

// ---------- conexión ----------
function send(msg) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(msg)); }
function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onopen = () => { $("conn").hidden = true; sendStyles(); };
  ws.onclose = () => { $("conn").hidden = false; mine.clear(); setTimeout(connect, 1000); };
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.type === "meters") onMeters(m);
    else if (m.type === "error") showBanner(m.message, true);
  };
}

// ---------- medidores ----------
const fmt = (v, d = 0) => (v == null ? "–" : v.toFixed(d));
function onMeters(m) {
  playing = m.playing;
  $("play").textContent = playing ? "■ Parar" : "▶ Tocar";
  $("play").classList.toggle("on", playing);
  $("rec").disabled = !playing;
  $("m-avg").textContent = fmt(m.frame.avg, 1);
  $("m-p95").textContent = fmt(m.frame.p95, 1);
  $("m-max").textContent = fmt(m.frame.max, 1);
  const pct = m.frame.avg == null ? 0 : Math.min(100, (m.frame.avg / 60) * 100);
  $("m-bar").style.width = pct + "%";
  $("m-bar").style.background = m.frame.avg > 40 ? "var(--bad)" : m.frame.avg > 32 ? "var(--warn)" : "var(--ok)";
  $("m-lat").textContent = playing ? fmt(m.latency_ms) : "–";
  $("m-buf").textContent = playing ? fmt(m.buffer_ms) : "–";
  if (m.vram) {
    $("m-vram").textContent = (m.vram.used_mb / 1024).toFixed(1);
    $("m-vram2").textContent = `/ ${(m.vram.total_mb / 1024).toFixed(0)} GB`;
  } else { $("m-vram").textContent = "–"; $("m-vram2").textContent = "sin GPU"; }
  $("m-cuts").textContent = m.underruns;
  $("m-late").textContent = m.late ? `${m.late} cuadros lentos` : "";
  $("m-cuts-box").classList.toggle("alert", m.underruns > 0);

  const rec = m.recording;
  $("rec").classList.toggle("rec-on", rec.active);
  $("rec").textContent = rec.active ? `■ ${rec.seconds.toFixed(0)} s` : "● Grabar";
  if (!rec.active && rec.last)
    $("recinfo").innerHTML = `Última: <a href="/recordings/${rec.last.file}">${rec.last.file}</a> (${rec.last.seconds} s)`;

  $("style-status").textContent = m.style.status === "calculando" ? "calculando…" : (m.style.error || "");
  $("output-note").textContent = m.output && m.output.simulated ? "Salida simulada: no hay placa de audio disponible." : "";
  $("midi-note").textContent = m.midi.error || "";
  const inp = m.input;
  $("in-level-box").hidden = inp.name == null;
  $("in-level").style.width = Math.min(100, Math.sqrt(inp.level) * 100) + "%";
  $("in-level").style.background = inp.level > 0.98 ? "var(--bad)" : "var(--ok)";
  $("input-note").textContent = inp.error || (inp.name == null ? "" :
    inp.mode === "ritmo" ? (inp.simulated ? `Batería de prueba a ${inp.simulated} BPM (no es tu batería).` : "Escuchando tu ritmo.")
      : `${inp.status}${inp.age != null ? ` · estilo actualizado hace ${inp.age.toFixed(0)} s` : ""}`);
  onAccomp(m.accomp, inp);

  remote = new Set(m.notes);
  paintKeys();

  let msg = null, bad = false;
  if (m.error) { msg = m.error; bad = true; }
  else if (playing && m.frame.p95 > 40 && m.frames > 50) {
    msg = `No llega a tiempo real: p95 de ${m.frame.p95.toFixed(0)} ms por cuadro (el límite es 40). Habrá cortes.`; bad = true;
  } else if (engineWarning) msg = engineWarning;
  showBanner(msg, bad);
}
function showBanner(msg, bad) {
  const b = $("banner");
  b.hidden = !msg; b.textContent = msg || ""; b.classList.toggle("bad", !!bad);
}

// ---------- transporte ----------
$("play").onclick = () => send(playing ? { type: "stop" } : { type: "play", device: deviceId() });
$("rec").onclick = () => send({ type: "record", on: !$("rec").classList.contains("rec-on") });
$("reset").onclick = () => send({ type: "reset" });
$("panic").onclick = () => { mine.clear(); send({ type: "panic" }); };
const deviceId = () => ($("output").value === "" ? null : Number($("output").value));
$("output").onchange = () => send({ type: "output", device: deviceId() });
$("midi").onchange = () => send({ type: "midi", name: $("midi").value });
$("input").onchange = $("input-mode").onchange = () => {
  const on = $("input").value !== "", mode = $("input-mode").value;
  send({ type: "input", device: on ? Number($("input").value) : null, mode });
  syncLiveSlot(on && mode === "estilo");
};

// ---------- acompañar mi ritmo ----------
const ACC_STATES = {
  "apagado": "Apagado", "sin entrada": "Elegí la entrada de audio de tu batería", "esperando": "Esperando que toques…",
  "escuchando": "Escuchando tu ritmo…", "entrando": "Te entendí: entro en el próximo compás", "siguiendo": "Tocando con vos",
};
const ACC_PRESETS = [
  ["Pop · Am F C G", "Am F C G"], ["Rock · E A B A", "E A B A"], ["Funk · Em7 (un acorde)", "Em7"],
  ["Blues en La (12 compases)", "A7 A7 A7 A7 D7 D7 A7 A7 E7 D7 A7 E7"], ["Jazz · Dm7 G7 Cmaj7 Cmaj7", "Dm7 G7 Cmaj7 Cmaj7"],
  ["Reggae · Am Dm", "Am Dm"], ["Balada · C G Am F", "C G Am F"], ["Menor · Dm Bb F C", "Dm Bb F C"],
];
const PATTERN_NAMES = { ninguno: "Ninguno", redondas: "Redondas (una por compás)", blancas: "Blancas (1 y 3)", negras: "Negras (cada tiempo)",
  corcheas: "Corcheas", sincopado: "Sincopado", sostenidos: "Sostenidos", "2y4": "Golpes en 2 y 4", contratiempo: "A contratiempo" };
let lastBeat = 0;
function sendAccomp(values) { send({ type: "accomp", values }); }
function onAccomp(a, inp) {
  const st = a.enabled ? (inp.name == null ? "sin entrada" : a.state) : "apagado";
  $("acc-state").textContent = ACC_STATES[st] || st;
  $("acc-bpm").textContent = a.bpm ? a.bpm.toFixed(0) : "–";
  $("acc-pos").textContent = st === "siguiendo" ? `Compás ${a.bar} · tiempo ${a.beat} · acorde ${a.chord}` : "";
  $("acc-error").textContent = a.error || "";
  const led = $("acc-led");
  led.className = "led" + (st === "siguiendo" ? " on" : st === "apagado" ? "" : " wait");
  if (st === "siguiendo" && a.beat !== lastBeat) { led.classList.add("beat"); setTimeout(() => led.classList.remove("beat"), 90); }
  lastBeat = a.beat || 0;
  $("accomp-card").classList.toggle("active", !!a.enabled);
}
$("acc-on").onchange = () => {
  const on = $("acc-on").checked;
  sendAccomp({ enabled: on, chords: $("acc-chords").value, bass: $("acc-bass").value, comp: $("acc-comp").value,
               offset_ms: Number($("acc-offset").value) });
  if (on) {   // para que el modelo toque SOLO lo que va a tiempo: sin batería propia, ataques marcados, solo las notas dadas
    $("drumless").checked = $("onsetmode").checked = $("solo").checked = true; $("s-unmask").disabled = true;
    send({ type: "set", values: { drumless: true, onsetmode: true, unmask: 127 } });
    if ($("input-mode").value !== "ritmo") { $("input-mode").value = "ritmo"; $("input").onchange(); }
  }
};
$("acc-chords").onchange = () => sendAccomp({ chords: $("acc-chords").value });
$("acc-presets").onchange = () => { if ($("acc-presets").value) { $("acc-chords").value = $("acc-presets").value; $("acc-presets").value = ""; $("acc-chords").onchange(); } };
$("acc-bass").onchange = () => sendAccomp({ bass: $("acc-bass").value });
$("acc-comp").onchange = () => sendAccomp({ comp: $("acc-comp").value });
$("acc-offset").oninput = () => { $("acc-offset").nextElementSibling.textContent = $("acc-offset").value; sendAccomp({ offset_ms: Number($("acc-offset").value) }); };
$("acc-half").onclick = () => send({ type: "tempo", factor: 0.5 });
$("acc-double").onclick = () => send({ type: "tempo", factor: 2 });
$("acc-anchor").onclick = () => send({ type: "anchor" });
$("refresh").onclick = loadState;

// ---------- sliders ----------
const SLIDERS = [
  ["temperature", "Temperatura", 0, 2, 0.05, "Más alto = más variación"],
  ["top_k", "Top-K", 1, 200, 1, ""],
  ["cfg_style", "Fuerza del estilo", 0, 5, 0.1, "Cuánto obedece a los prompts"],
  ["cfg_notes", "Fuerza de las notas", 0, 5, 0.1, "Cuánto obedece a lo que tocás"],
  ["cfg_drums", "Fuerza de batería", 0, 5, 0.5, ""],
  ["unmask", "Ancho libre (semitonos)", 0, 24, 1, "Alrededor de tus notas, el modelo no agrega otras"],
];
const AUDIO_SLIDERS = [
  ["volume", "Volumen", 0, 2, 0.01, ""],
  ["buffer_ms", "Colchón (ms)", 40, 400, 10, "Más colchón = menos cortes, más latencia"],
];
function buildSliders(host, defs) {
  for (const [key, label, min, max, step, tip] of defs) {
    const row = document.createElement("div");
    row.className = "slider"; row.title = tip;
    row.innerHTML = `<label for="s-${key}">${label}</label><input id="s-${key}" type="range" min="${min}" max="${max}" step="${step}"><output></output>`;
    const inp = row.querySelector("input"), out = row.querySelector("output");
    inp.oninput = () => { out.textContent = inp.value; send({ type: "set", values: { [key]: Number(inp.value) } }); };
    host.appendChild(row);
  }
}
function setSlider(key, v) {
  const inp = $("s-" + key); if (!inp) return;
  inp.value = v; inp.nextElementSibling.textContent = inp.value;
}
for (const id of ["drumless", "onsetmode"]) $(id).onchange = () => send({ type: "set", values: { [id]: $(id).checked } });
$("solo").onchange = () => {
  send({ type: "set", values: { unmask: $("solo").checked ? 127 : Number($("s-unmask").value) } });
  $("s-unmask").disabled = $("solo").checked;
};
$("seed").onchange = () => send({ type: "set", values: { seed: Number($("seed").value) || 0 } });
$("reseed").onclick = () => { $("seed").value = Math.floor(Math.random() * 1e6); $("seed").onchange(); };

// ---------- estilos ----------
function defaultPos(i) {
  const a = (i / MAX_SLOTS) * 2 * Math.PI - Math.PI / 2;
  return { x: 0.5 + 0.36 * Math.cos(a), y: 0.5 + 0.36 * Math.sin(a) };
}
function newSlot(text = "", weight = 1) {
  let n = 0; while (slots.some((s) => s.id === "s" + n)) n++;
  return { id: "s" + n, text, weight, audio: false, clip: "", ...defaultPos(n) };
}
const slotColor = (s) => (s.live ? "#ffffff" : COLORS[Number(s.id.slice(1)) % COLORS.length]);
function syncLiveSlot(on) {
  const has = slots.some((s) => s.live);
  if (on && !has) slots.unshift({ id: "live", text: "", weight: 1, audio: false, live: true, clip: "", x: 0.14, y: 0.5 });
  if (!on && has) slots = slots.filter((s) => !s.live);
  if (on !== has) { renderSlots(); sendStyles(); }
}
function saveSlots() { localStorage.setItem("mrt2jam.slots", JSON.stringify({ slots, cursor })); }
let styleTimer = null;
function sendStyles(delay = 0) {
  clearTimeout(styleTimer);
  styleTimer = setTimeout(() => {
    send({ type: "styles", slots: slots.map(({ id, text, weight, audio, live }) => ({ id, text, weight, audio, live: !!live })) });
    saveSlots();
  }, delay);
}
function renderSlots() {
  const host = $("slots"); host.innerHTML = "";
  slots.forEach((s, i) => {
    const row = document.createElement("div"); row.className = "slot";
    const color = slotColor(s);
    row.innerHTML = `<span class="dot" style="background:${color}"></span>` +
      (s.live ? `<span class="clip" title="Sigue el estilo de lo que entra por la interfaz de audio">🎙 Entrada en vivo</span>` : s.audio ? `<span class="clip" title="${esc(s.clip)}">♪ ${esc(s.clip)}</span>`
               : `<input type="text" placeholder="Describí un estilo (en inglés funciona mejor)" aria-label="Estilo ${i + 1}">`) +
      `<input type="range" min="0" max="2" step="0.01" aria-label="Peso del estilo ${i + 1}"><span class="w"></span>` +
      (s.live ? `<span></span>` : `<button class="aud" title="${s.audio ? "Volver a texto" : "Usar un clip de audio como referencia"}">${s.audio ? "Texto" : "♪ Clip"}</button>`) +
      `<button class="del" title="Quitar" aria-label="Quitar estilo ${i + 1}">✕</button>`;
    const txt = row.querySelector("input[type=text]"), rng = row.querySelector("input[type=range]"), w = row.querySelector(".w");
    if (txt) { txt.value = s.text; txt.oninput = () => { s.text = txt.value; sendStyles(500); drawSurface(); }; }
    rng.value = s.weight; w.textContent = s.weight.toFixed(2);
    rng.oninput = () => { s.weight = Number(rng.value); w.textContent = s.weight.toFixed(2); sendStyles(); drawSurface(); };
    if (!s.live) row.querySelector(".aud").onclick = () => (s.audio ? clearClip(s) : pickClip(s));
    row.querySelector(".del").onclick = () => {
      if (s.live) { $("input").value = ""; $("input").onchange(); return; }
      if (s.audio) fetch(`/api/style-audio/${s.id}`, { method: "DELETE" });
      slots = slots.filter((x) => x !== s); renderSlots(); sendStyles();
    };
    host.appendChild(row);
  });
  $("add-slot").disabled = textSlots() >= MAX_SLOTS;
  drawSurface();
}
function pickClip(s) {
  const inp = document.createElement("input");
  inp.type = "file"; inp.accept = "audio/*,.wav,.flac,.ogg,.mp3";
  inp.onchange = async () => {
    const f = inp.files[0]; if (!f) return;
    $("style-status").textContent = "analizando clip…";
    const r = await fetch(`/api/style-audio/${s.id}?name=${encodeURIComponent(f.name)}`, { method: "POST", body: f });
    if (!r.ok) { showBanner((await r.json()).detail || "No pude usar ese audio.", true); return; }
    s.audio = true; s.clip = f.name; renderSlots(); sendStyles();
  };
  inp.click();
}
function clearClip(s) {
  fetch(`/api/style-audio/${s.id}`, { method: "DELETE" });
  s.audio = false; s.clip = ""; renderSlots(); sendStyles();
}
$("add-slot").onclick = () => { if (textSlots() < MAX_SLOTS) { slots.push(newSlot()); renderSlots(); } };
$("presets").onchange = () => {
  const v = $("presets").value; if (!v) return;
  const empty = slots.find((s) => !s.audio && !s.text.trim());
  if (empty) empty.text = v; else if (textSlots() < MAX_SLOTS) slots.push(newSlot(v)); else slots[slots.length - 1].text = v;
  $("presets").value = ""; renderSlots(); sendStyles();
};

// ---------- superficie 2D (como Collider) ----------
const cv = $("surface"), cx = cv.getContext("2d");
let drag = null;
const textSlots = () => slots.filter((s) => !s.live).length;
const usable = (s) => (s.live || s.audio ? true : s.text.trim() !== "");
function drawSurface() {
  const W = cv.width, H = cv.height;
  cx.clearRect(0, 0, W, H);
  cx.font = "13px Segoe UI, sans-serif"; cx.textAlign = "center";
  const pts = slots.filter(usable);
  for (const s of pts) {
    const x = s.x * W, y = s.y * H, color = slotColor(s);
    cx.globalAlpha = 0.18; cx.fillStyle = color;
    cx.beginPath(); cx.arc(x, y, 10 + 34 * Math.min(1, s.weight), 0, 7); cx.fill();
    cx.globalAlpha = 1; cx.beginPath(); cx.arc(x, y, 8, 0, 7); cx.fill();
    cx.fillStyle = "#e8e6e1";
    const label = s.live ? "🎙 Entrada en vivo" : s.audio ? "♪ " + s.clip : s.text;
    cx.fillText(label.length > 26 ? label.slice(0, 25) + "…" : label, Math.max(70, Math.min(W - 70, x)), y < 30 ? y + 26 : y - 14);
  }
  cx.strokeStyle = "#fff"; cx.lineWidth = 2;
  cx.beginPath(); cx.arc(cursor.x * W, cursor.y * H, 11, 0, 7); cx.stroke();
  cx.beginPath(); cx.arc(cursor.x * W, cursor.y * H, 2, 0, 7); cx.stroke();
  if (!pts.length) { cx.fillStyle = "#8f95a1"; cx.fillText("Escribí al menos un estilo para verlo acá", W / 2, H / 2 + 34); }
}
function weightsFromCursor() {
  const pts = slots.filter(usable); if (!pts.length) return;
  const asp = cv.width / cv.height;
  const raw = pts.map((s) => 1 / (((s.x - cursor.x) * asp) ** 2 + (s.y - cursor.y) ** 2 + 0.004));
  const max = Math.max(...raw);
  pts.forEach((s, i) => { const w = raw[i] / max; s.weight = w < 0.03 ? 0 : Math.round(w * 100) / 100; });
  renderSlots(); sendStyles();
}
function surfacePos(e) {
  const r = cv.getBoundingClientRect();
  return { x: Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), y: Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)) };
}
cv.onpointerdown = (e) => {
  const p = surfacePos(e), asp = cv.width / cv.height;
  const hit = slots.filter(usable).find((s) => Math.hypot((s.x - p.x) * asp, s.y - p.y) < 0.06);
  const onCursor = Math.hypot((cursor.x - p.x) * asp, cursor.y - p.y) < 0.07;
  drag = hit && !onCursor ? hit : cursor;
  cv.setPointerCapture(e.pointerId); cv.onpointermove(e);
};
cv.onpointermove = (e) => { if (!drag) return; Object.assign(drag, surfacePos(e)); weightsFromCursor(); };
cv.onpointerup = cv.onpointercancel = () => { drag = null; saveSlots(); };

// ---------- piano ----------
const NAMES = ["C", "", "D", "", "E", "F", "", "G", "", "A", "", "B"];
const KEYMAP = "awsedftgyhujkolp";       // semitonos 0..15 desde el Do central del piano en pantalla
const OCTAVES = 3;
function buildPiano() {
  const host = $("piano"); host.innerHTML = "";
  const whites = OCTAVES * 7, ww = 100 / whites;
  let wi = 0;
  for (let p = octave; p < octave + OCTAVES * 12; p++) {
    const black = NAMES[p % 12] === "";
    const k = document.createElement("div");
    k.className = "key " + (black ? "black" : "white"); k.dataset.pitch = p;
    if (black) { k.style.left = wi * ww - ww * 0.3 + "%"; k.style.width = ww * 0.6 + "%"; }
    else { k.style.left = wi * ww + "%"; k.style.width = ww + "%"; wi++; }
    const kb = p - (octave + 12);
    const hint = kb >= 0 && kb < KEYMAP.length ? KEYMAP[kb].toUpperCase() : "";
    k.textContent = p % 12 === 0 ? `C${Math.floor(p / 12) - 1}${hint ? " · " + hint : ""}` : hint;
    host.appendChild(k);
  }
  $("oct-label").textContent = `C${octave / 12 - 1}–B${octave / 12 + OCTAVES - 2}`;
  paintKeys();
}
function paintKeys() {
  for (const k of $("piano").children) {
    const p = Number(k.dataset.pitch);
    k.classList.toggle("on", mine.has(p) || remote.has(p));
  }
}
function noteOn(p) { if (p < 0 || p > 127 || mine.has(p)) return; mine.add(p); send({ type: "note", on: true, pitch: p }); paintKeys(); }
function noteOff(p) { if (!mine.delete(p)) return; send({ type: "note", on: false, pitch: p }); paintKeys(); }
function shiftOctave(d) {
  const o = octave + d * 12; if (o < 0 || o + OCTAVES * 12 > 120) return;
  for (const p of [...mine]) noteOff(p);
  octave = o; buildPiano();
}
$("oct-down").onclick = () => shiftOctave(-1);
$("oct-up").onclick = () => shiftOctave(1);
// mouse / táctil, con glissando
let pointerNote = null;
const pitchAt = (e) => { const el = document.elementFromPoint(e.clientX, e.clientY); return el && el.classList.contains("key") ? Number(el.dataset.pitch) : null; };
$("piano").onpointerdown = (e) => { e.preventDefault(); $("piano").setPointerCapture(e.pointerId); pointerNote = pitchAt(e); if (pointerNote != null) noteOn(pointerNote); };
$("piano").onpointermove = (e) => {
  if (!(e.buttons & 1) && e.pointerType === "mouse") return;
  if (!$("piano").hasPointerCapture(e.pointerId)) return;
  const p = pitchAt(e); if (p === pointerNote) return;
  if (pointerNote != null) noteOff(pointerNote);
  pointerNote = p; if (p != null) noteOn(p);
};
$("piano").onpointerup = $("piano").onpointercancel = () => { if (pointerNote != null) noteOff(pointerNote); pointerNote = null; };
// teclado de la computadora
const typing = (e) => ["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName) && e.target.type !== "range" && e.target.type !== "checkbox";
const heldKeys = new Map();
window.addEventListener("keydown", (e) => {
  if (typing(e) || e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
  const k = e.key.toLowerCase();
  if (k === "z") return shiftOctave(-1);
  if (k === "x") return shiftOctave(1);
  const i = KEYMAP.indexOf(k);
  if (i >= 0 && !heldKeys.has(k)) { const p = octave + 12 + i; heldKeys.set(k, p); noteOn(p); e.preventDefault(); }
});
window.addEventListener("keyup", (e) => {
  const k = e.key.toLowerCase();
  if (heldKeys.has(k)) { noteOff(heldKeys.get(k)); heldKeys.delete(k); }
});
window.addEventListener("blur", () => { for (const p of [...mine]) noteOff(p); heldKeys.clear(); });

// ---------- carga inicial ----------
async function loadState() {
  state = await (await fetch("/api/state")).json();
  const e = state.engine;
  engineWarning = e.warning;
  $("engine").textContent = e.demo ? "DEMO · sin modelo" : `${e.model} · ${e.mode === "compiled-frame" ? "compilado (cuadro)" : e.mode === "compiled" ? "compilado" : "eager"}${e.gpu ? " · " + e.gpu : ""}`;
  $("engine").className = "badge " + (e.demo || !e.mode.startsWith("compiled") ? "warn" : "ok");

  const out = $("output"), prevOut = out.value;
  out.innerHTML = '<option value="">Predeterminada del sistema</option>';
  for (const d of state.outputs) out.add(new Option(`${d.name}${d.default ? " (predeterminada)" : ""}`, d.id));
  out.value = state.device != null ? state.device : prevOut;
  if (state.outputs_error) $("output-note").textContent = state.outputs_error;

  const midi = $("midi");
  midi.innerHTML = '<option value="">Ninguno (usar el piano de la pantalla)</option>';
  for (const n of state.midi_ports) midi.add(new Option(n, n));
  midi.value = state.midi || "";
  if (!state.midi && state.midi_ports.length === 1) { midi.value = state.midi_ports[0]; midi.onchange(); }
  if (state.midi_error) $("midi-note").textContent = state.midi_error;

  const input = $("input");
  input.innerHTML = '<option value="">Ninguna</option>';
  for (const d of state.inputs) input.add(new Option(`${d.name} (${d.channels} canales)`, d.id));
  input.value = state.input != null ? state.input : "";
  $("input-mode").value = state.input_mode;
  syncLiveSlot(state.input != null && state.input_mode === "estilo");

  const ac = state.accomp;
  if ($("acc-bass").options.length === 0) {
    for (const k of ac.bass_patterns) $("acc-bass").add(new Option(PATTERN_NAMES[k] || k, k));
    for (const k of ac.comp_patterns) $("acc-comp").add(new Option(PATTERN_NAMES[k] || k, k));
    for (const [label, v] of ACC_PRESETS) $("acc-presets").add(new Option(label, v));
  }
  $("acc-on").checked = ac.enabled; $("acc-chords").value = ac.chords;
  $("acc-bass").value = ac.bass; $("acc-comp").value = ac.comp;
  $("acc-offset").value = ac.offset_ms; $("acc-offset").nextElementSibling.textContent = ac.offset_ms;

  const c = state.controls;
  for (const [k] of SLIDERS.concat(AUDIO_SLIDERS)) setSlider(k, c[k]);
  $("solo").checked = c.unmask >= 127; $("s-unmask").disabled = $("solo").checked;
  $("drumless").checked = c.drumless; $("onsetmode").checked = c.onsetmode; $("seed").value = c.seed;
  if ($("presets").options.length === 1) for (const p of state.presets) $("presets").add(new Option(p, p));
}
function init() {
  buildSliders($("sliders-audio"), AUDIO_SLIDERS);
  buildSliders($("sliders"), SLIDERS);
  try {
    const saved = JSON.parse(localStorage.getItem("mrt2jam.slots"));
    slots = saved.slots.filter((s) => !s.live).map((s) => ({ ...s, audio: false, clip: "" }));   // los clips no sobreviven al reinicio
    cursor = saved.cursor;
  } catch { slots = []; }
  if (!slots.length) slots = [newSlot("warm jazz piano trio", 1)], slots.push(newSlot("ambient synth pads", 0));
  renderSlots(); buildPiano();
  loadState().then(connect);
}
init();
