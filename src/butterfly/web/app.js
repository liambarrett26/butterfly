"use strict";
const $ = id => document.getElementById(id);
const el = (tag, props = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "style") for (const [n, x] of Object.entries(v)) n.startsWith("--") ? e.style.setProperty(n, x) : e.style[n] = x;
    else if (k in e && k !== "role" && k !== "list") e[k] = v;
    else e.setAttribute(k, v);
  }
  e.append(...kids.filter(x => x != null));
  return e;
};
const clone = x => JSON.parse(JSON.stringify(x));
const clamp = (x, a, b) => Math.min(Math.max(x, a), b);
const mmss = s => { s = Math.max(0, s || 0); return Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0"); };
const ICONS = {
  play: '<path d="M7 4.5v15l12-7.5z" fill="currentColor" stroke="none"/>', pause: '<path d="M7 5h3.5v14H7zM13.5 5H17v14h-3.5z" fill="currentColor" stroke="none"/>',
  undo: '<path d="M8 5 4 9l4 4M4 9h10a6 6 0 0 1 0 12h-3"/>', redo: '<path d="m16 5 4 4-4 4M20 9H10a6 6 0 0 0 0 12h3"/>',
  full: '<path d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5"/>', keys: '<rect x="3" y="6" width="18" height="12" rx="2"/><path d="M7 10h.01M11 10h.01M15 10h.01M8 14h8"/>',
  split: '<path d="M12 3v18M8 8 4 12l4 4M16 8l4 4-4 4"/>', still: '<path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.5"/>',
  folder: '<path d="M3 6h6l2 2.5h10V19H3z"/>', lock: '<rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>', open: '<rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 7.5-2"/>',
  swap: '<path d="M7 4 3 8l4 4M3 8h14M17 12l4 4-4 4M21 16H7"/>', copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V4H4v12h4"/>', bin: '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/>',
  dice: '<path d="M4 12a8 8 0 0 1 14-5l2 2M20 4v5h-5M20 12a8 8 0 0 1-14 5l-2-2M4 20v-5h5"/>', up: '<path d="M7 11v9H4v-9zM7 11l4-8c2 0 3 1 2.500 3L13 9h6l-1.500 11H7"/>', down: '<path d="M7 13V4H4v9zM7 13l4 8c2 0 3-1 2.500-3L13 15h6L17.500 4H7"/>',
  no: '<circle cx="12" cy="12" r="8.500"/><path d="m6 6 12 12"/>', search: '<circle cx="10.500" cy="10.500" r="6.500"/><path d="m15.500 15.500 5 5"/>', stop: '<path d="M7 7h10v10H7z" fill="currentColor" stroke="none"/>',
};
const icon = name => { const s = document.createElementNS("http://www.w3.org/2000/svg", "svg"); s.setAttribute("viewBox", "0 0 24 24"); s.setAttribute("class", "ic"); s.setAttribute("aria-hidden", "true"); s.innerHTML = ICONS[name]; return s; };
const thumb = (c, t, w = 320) => `/thumb?source=${encodeURIComponent(c.source)}&t=${Math.max(0, t).toFixed(1)}&w=${w}`;

const shell = window.webkit?.messageHandlers?.butterfly;      // the Mac app around this page, when there is one
const tell = (kind, more = {}) => shell ? shell.postMessage({kind, ...more}) : Promise.resolve(null);
if (shell) document.documentElement.classList.add("mac");

// tab: what the settings show (the reel, or the selected cut). drawer: what the footage drawer shows, or "". fact: the line that is open
let opt, state = {}, P = null, moments = [], sel = null, tab = "reel", drawer = "", fact = "style", undo = [], redo = [];
let sending = 0, localRev = -1, shownDraft = -1, sendTimer = 0, filter = "all", lastFolder = "";
const video = $("video");

async function api(path, body) {
  let r;
  try { r = await fetch(path, body === undefined ? {} : {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)}); }
  catch { throw Object.assign(new Error("Butterfly has stopped. Open it again to carry on: everything up to your last change is saved."), {offline: true}); }
  const d = await r.json().catch(() => ({error: "Butterfly stopped responding"}));
  if (!r.ok) throw Object.assign(new Error(r.status === 403 ? "Butterfly was restarted. Use the window it opened." : d.error || r.statusText), {stale: d.stale, refused: r.status === 400, offline: r.status === 403});
  return d;
}
let toastTimer;
function toast(msg, good = false, extra) {
  const t = $("toast");
  t.replaceChildren(msg, extra || "");
  t.className = good ? "good" : "";
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.hidden = true, good ? 9000 : 7000);
}
const attempt = f => async (...a) => { try { await f(...a); } catch (e) { toast(e.message); } };

// ------------------------------------------------------------------ the edit
const WORDS = {semantic: "a good moment", aesthetic: "a beautiful frame", colour: "strong colour", action: "smooth action", subject: "movement", audio: "a loud moment", laughter: "laughter", cheering: "cheering", splash: "a splash", speech: "voices", faces: "faces", people: "people", water: "going into the water"};
const reasons = why => [...new Set((why || "").split(", ").map(x => WORDS[x.split(" ")[0]]).filter(Boolean))].slice(0, 3).join(", ");
const total = () => P ? P.cuts.reduce((s, c) => s + c.dur, 0) : 0;
const startOf = i => P.cuts.slice(0, i).reduce((s, c) => s + c.dur, 0);
const landing = i => startOf(i) + (i ? P.cuts[i].tdur / 2 : 0) + .05;      // just past the way in, where the cut itself shows
const selected = () => {                                    // a swap undone brings another cut to the same place: that one is meant
  if (!P || !sel) return undefined;
  let i = P.cuts.findIndex(c => c.id === sel);
  if (i < 0 && P.cuts.length) { i = Math.min(selected.at || 0, P.cuts.length - 1); sel = P.cuts[i].id; }
  selected.at = i;
  return P.cuts[i];
};
const spanOf = c => { // mirrors engine.source_span closely enough for display
  const w = Math.min(.45, c.dur * .4), extra = c.speed * 3 * w / 3;
  return c.dur * c.speed + (c.ramp === "punch" ? 2 : c.ramp === "none" ? 0 : 1) * extra;
};
function change(f, {group} = {}) {
  const before = clone(P);
  f(P);
  if (JSON.stringify(before) === JSON.stringify(P)) return;
  if (!group || change.group !== group) undo.push(before);
  const back = group && JSON.stringify(undo.at(-1)) === JSON.stringify(P);      // typed and taken back: nothing to undo
  if (back) undo.pop();
  change.group = back ? null : group;
  clearTimeout(change.timer);
  change.timer = setTimeout(() => change.group = null, 900);
  if (undo.length > 100) undo.shift();
  redo = [];
  send();
  render(group);
}
function send() {
  sending++;
  status();
  clearTimeout(sendTimer);
  sendTimer = setTimeout(deliver, 350);
}
const payload = () => ({project: clone(P), snap: $("snap").checked && !!send.snap, base: localRev < 0 ? undefined : localRev});
let onTheWay = null;
async function deliver() {                                // one at a time, each built on the one before
  clearTimeout(sendTimer);
  if (onTheWay) { await onTheWay; if (!sending) return; }
  const n = sending, body = payload(), from = agreed;
  send.snap = false;
  onTheWay = api("/api/project", body).then(r => {
    localRev = r.rev; lost = false; agreed = body.project;
    if (n === sending) sending = 0; else { clearTimeout(sendTimer); sendTimer = setTimeout(deliver, 350); }
  }).catch(e => {
    if (e.offline) { lost = true; send.snap = send.snap || body.snap; sendTimer = setTimeout(deliver, 2500); return; }
    if (e.stale && from) return rebase(from, e);
    sending = 0; localRev = -1; undo.pop();                 // refused: go back to what Butterfly has
    toast(e.message);
  }).finally(() => { onTheWay = null; status(); });
  await onTheWay;
  tick();
}
async function rebase(from, e) {                          // a new take arrived while typing: put the words and settings on it
  const now = await api("/api/state"), mine = Object.keys(P).filter(k => !["cuts", "length", "asked", "music"].includes(k) && JSON.stringify(P[k]) !== JSON.stringify(from[k]));
  const cutsToo = JSON.stringify(P.cuts) !== JSON.stringify(from.cuts) || JSON.stringify(P.music) !== JSON.stringify(from.music);
  if (!now.project) return;
  const next = clone(now.project);
  for (const k of mine) next[k] = P[k];
  P = next; agreed = clone(now.project); localRev = now.rev; state = now;
  sending = mine.length ? 1 : 0;
  if (mine.length) { clearTimeout(sendTimer); sendTimer = setTimeout(deliver, 50); }
  if (cutsToo) toast(e.message);
  render(true);
}
let agreed = null;                                         // the edit as Butterfly last had it
let lost = false;
function status() {
  if ($("editor").hidden || state.job && state.job.kind === "export" && !lost) return;
  $("status").textContent = lost ? "Not saved. Butterfly has stopped" : sending ? "Saving…" : P && state.job?.kind === "make" ? "Cutting your reel…" : P && state.job?.kind === "draft" ? "Updating the preview…" : "";
  $("status").classList.toggle("bad", lost);
}
addEventListener("pagehide", () => { if (sending && P) fetch("/api/project", {method: "POST", keepalive: true, headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload())}).catch(() => {}); });
function travel(from, to) {
  if (!from.length) return;
  to.push(clone(P));
  P = from.pop();
  change.group = null;
  send(); render();
}
const reshape = f => { send.snap = true; change(f); };
function removeCut(id) {
  if (P.cuts.length < 2) return toast("A reel needs at least one cut");
  const i = P.cuts.findIndex(c => c.id === id);
  reshape(p => p.cuts.splice(i, 1));
  sel = (P.cuts[i] || P.cuts[i - 1]).id;
  render();
}
function duplicate() {
  const c = selected(); if (!c) return;
  const n = {...clone(c), id: newId()}, i = P.cuts.indexOf(c);
  reshape(p => p.cuts.splice(i + 1, 0, n)); sel = n.id; render();
}
function toggleLock() { const c = selected(); if (c) { change(p => { const x = p.cuts.find(y => y.id === c.id); x.locked = !x.locked; }); drawPane(); } }
const newId = () => Math.random().toString(16).slice(2, 10).padEnd(8, "0");
function fromMoment(m, dur) {
  return {source: m.source, kind: m.kind, start: m.start, dur: dur || (m.kind === "photo" ? 2 : Math.min(m.dur, 2.5)), speed: 1, ramp: "none", transition: "cut",
    tdur: 0, fit: "auto", focus: [], move: m.kind === "photo" ? "in" : "none", roll: 0, sway: [], turn: 0, grade: {}, volume: 1, text: "", score: m.score, why: m.why, locked: false, id: newId()};
}
function useMoment(m, replace) {
  const c = selected();
  if (replace && c && c.locked) return toast("This cut is locked. Unlock it first, or use + to add the moment after it");
  if (replace && c) {
    const n = fromMoment(m, c.dur);
    Object.assign(n, {transition: c.transition, tdur: c.tdur, text: c.text, id: newId()});
    change(p => p.cuts[p.cuts.findIndex(x => x.id === c.id)] = n);
    sel = n.id;
  } else {
    const n = fromMoment(m), i = c ? P.cuts.findIndex(x => x.id === c.id) + 1 : P.cuts.length;
    reshape(p => p.cuts.splice(i, 0, n));
    sel = n.id;
  }
  render();
}

// ------------------------------------------------------------------ drawing
function render(soft) {
  if (!P) return;
  $("undo").disabled = !undo.length; $("redo").disabled = !redo.length;
  $("reelName").textContent = P.title || P.folder.split("/").pop();
  $("reelName").title = P.folder;
  tell("edit", {undo: undo.length > 0, redo: redo.length > 0, title: $("reelName").textContent, folder: P.folder, cut: !!selected()});
  drawLane();
  if (!soft) drawPane();
}
const gone = c => (state.missing || []).includes(c.source);
// how each join looks between two pictures, 18 wide and 84 high
const JOIN = {cut: "", fade: '<path d="M0 0H18L0 84H18Z"/>', dip: '<path class="night" d="M0 0H18L9 42L18 84H0L9 42Z"/>', flash: '<path class="sun" d="M0 0H18L9 42L18 84H0L9 42Z"/>',
  whip: '<path d="M11 0H18L7 84H0Z"/>', whip_up: '<path d="M0 52L9 30L18 52V60L9 38L0 60Z"/><path class="line" d="M9 0V84"/>', zoom: '<path class="line" d="M9 0V33M9 51V84"/><circle class="line" cx="9" cy="42" r="8"/>',
  slide: '<path d="M4 0L16 42L4 84H0L11 42L0 0Z"/>', leak: '<path class="leak" d="M9 0C20 24 20 60 9 84C-2 60 -2 24 9 0Z"/>'};
const NAMES = {cut: "Straight cut", fade: "Crossfade", dip: "Dip to black", flash: "Flash", whip: "Whip", whip_up: "Whip up", zoom: "Zoom through", slide: "Slide", leak: "Light leak"};
const SECTION = {intro: "Intro", build: "Build", main: "Main", break: "Break", final: "Finale", outro: "Outro"};
function drawLane() {
  const T = total() || 1, pc = x => 100 * x / T + "%";
  const every = [1, 2, 5, 10, 15, 30, 60].find(s => s / T * $("track").clientWidth > 64) || 60;
  $("ruler").replaceChildren(...Array.from({length: Math.floor((T - every * .35) / every) + 1}, (_, i) => el("span", {textContent: mmss(i * every), style: {left: pc(i * every)}})));
  $("sections").replaceChildren(...(state.sections || []).map(s => el("span", {textContent: SECTION[s.name] || s.name, style: {left: pc(s.start), width: pc(s.end - s.start)}})));
  const kids = [];
  let t = 0;
  P.cuts.forEach((c, i) => {
    const e = el("div", {className: "cut" + (c.id === sel ? " sel" : "") + (gone(c) ? " gone" : ""), role: "option", tabIndex: 0, "aria-selected": c.id === sel,
      "aria-label": `Cut ${i + 1}, ${c.source}, ${c.dur.toFixed(1)} seconds`, title: `${gone(c) ? "This clip is missing from the folder\n" : ""}${c.source} at ${mmss(c.start)}${reasons(c.why) ? "\n" + reasons(c.why) : ""}`,
      style: {left: pc(t), width: `calc(${pc(c.dur)} - 2px)`}},
      el("div", {className: "tiles"}, ...tiles(c, c.dur / T * $("track").clientWidth)),
      el("span", {className: "d" + (c.speed !== 1 || c.ramp !== "none" ? " odd" : ""), textContent: c.dur.toFixed(1) + "s" + (c.speed !== 1 ? ` · ${+c.speed.toFixed(2)}×` : c.ramp !== "none" ? " · ramp" : "")}),
      el("span", {className: "l", textContent: c.text ? "T" : ""}, c.locked ? icon("lock") : null), el("i", {className: "h in", title: "Drag to change where it starts"}), el("i", {className: "h", title: "Drag to change the length"}));
    e.dataset.id = c.id;
    kids.push(e);
    if (i) {
      const j = el("button", {className: "join" + (c.transition === "cut" ? " cutj" : ""), title: NAMES[c.transition], tabIndex: -1,
        "aria-label": `Transition into cut ${i + 1}: ${NAMES[c.transition]}`, style: {left: pc(t)}, onclick: () => { sel = c.id; tab = "cut"; render(); }});
      j.innerHTML = JOIN[c.transition] && `<svg viewBox="0 0 18 84" preserveAspectRatio="none" aria-hidden="true">${JOIN[c.transition]}</svg>`;
      kids.push(j);
    }
    t += c.dur;
  });
  const focused = document.activeElement && document.activeElement.classList.contains("cut") ? document.activeElement.dataset.id : null;
  $("track").replaceChildren(...kids);
  if (focused) $("track").querySelector(`[data-id="${focused}"]`)?.focus();
  drawHead();
}
function tiles(c, px) {                                  // frames along a cut, as many as fit
  const n = clamp(Math.round(px / 138), 1, 12), span = spanOf(c), g = JSON.stringify(c.grade).length;
  return Array.from({length: n}, (_, k) => el("i", {style: {backgroundImage: `url("/look?source=${encodeURIComponent(c.source)}&t=${(c.start + (k + .5) / n * span).toFixed(1)}&look=${P.look}&g=${g}")`}}));
}
function drawHead() {
  const T = video.duration || total() || 1, w = $("track").clientWidth;
  $("head").style.left = w * clamp(video.currentTime / T, 0, 1) + "px";
  const now = mmss(video.currentTime) + " " + mmss(total());
  if (now !== drawHead.was) { drawHead.was = now; $("time").replaceChildren(el("b", {textContent: mmss(video.currentTime)}), " of " + mmss(total())); }
}
function slider(label, v, min, max, step, show, set) {
  const out = el("output", {textContent: show(v)});
  return el("div", {className: "row"}, el("label", {textContent: label}), el("input", {type: "range", min, max, step, value: v, "aria-label": label,
    oninput: e => { out.textContent = show(+e.target.value); set(+e.target.value); }}), out);
}
function select(label, v, options, set) {
  return el("div", {className: "row"}, el("label", {textContent: label}), el("select", {"aria-label": label, onchange: e => set(e.target.value)},
    ...Object.entries(options).map(([k, t]) => el("option", {value: k, textContent: t, selected: k === v}))));
}
const text = (label, v, set, ph = "") => el("div", {className: "row"}, el("label", {textContent: label}), el("input", {value: v, placeholder: ph, "aria-label": label, maxLength: 120, oninput: e => set(e.target.value)}));
const h3 = t => el("h3", {textContent: t}), hint = t => el("p", {className: "hint", textContent: t});
const cards = (items, cur, pick) => el("div", {className: "cards"}, ...Object.entries(items).map(([k, v]) =>
  el("button", {className: "card", "aria-pressed": k === cur, onclick: () => pick(k)}, el("b", {textContent: v.label}), el("span", {textContent: v.about}))));
const pct = v => Math.round(v * 100) + "%";

const lookOf = (c, look) => `/look?source=${encodeURIComponent(c.source)}&t=${(c.start + spanOf(c) / 2).toFixed(1)}&look=${look}`;
const metric = () => P.units !== "imperial";
const speedOf = v => metric() ? Math.round(v * 3.6) + " km/h" : Math.round(v * 2.23694) + " mph";
const heightOf = v => metric() ? Math.round(v).toLocaleString("en-GB") + " m" : Math.round(v * 3.28084).toLocaleString("en-GB") + " ft";
const farOf = v => (metric() ? v : v * .621371).toFixed(v < 10 ? 1 : 0) + (metric() ? " km" : " miles");
function trip() {
  const t = state.trip, facts = [["Top speed", speedOf(t.top)], ["Distance", farOf(t.km)], ["Highest", heightOf(t.high)], ["Height range", heightOf(t.high - t.low)]];
  return el("div", {},
    el("div", {className: "facts"}, ...facts.map(([k, v]) => el("div", {}, el("b", {textContent: v}), el("span", {textContent: k})))),
    select("Gauges", P.gauge, opt.gauges, v => change(p => p.gauge = v)),
    select("Units", P.units, {metric: "km/h and metres", imperial: "mph and feet"}, v => { change(p => p.units = v); drawPane(); }),
    el("div", {className: "btns"}, el("button", {textContent: "Put the top speed in the subtitle", onclick: () => { change(p => p.subtitle = "Top speed " + speedOf(t.top)); drawPane(); }}),
      moments.some(m => m.source === t.top_source) ? el("button", {textContent: "Add the fastest moment", onclick: () => useMoment({source: t.top_source, kind: "video", start: Math.max(t.top_at - 1.2, 0), dur: 2.5, score: 0, why: ""}, false)}) : null));
}
async function versions() {
  const list = await api("/api/versions"), d = $("dlg");
  d.className = "";
  d.replaceChildren(el("h2", {textContent: "Earlier versions"}), hint(list.length ? "Every time Butterfly remakes the reel, the one before is kept here." : "Nothing yet. When you change style or try another take, the reel you had is kept here."),
    el("div", {className: "vers"}, ...list.map(v => el("button", {onclick: attempt(async () => { d.close(); undo.push(clone(P)); redo = []; await api("/api/restore", {name: v.name}); localRev = -1; tick(); })},
      el("i", {}, ...v.shots.map(c => el("img", {src: thumb(c, c.start + .5, 160), alt: ""}))), el("span", {}, el("b", {textContent: `${v.style} · ${mmss(v.length)} · ${v.aspect}`}), el("small", {textContent: `${ago(v.at)}, ${new Date(v.at * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"})}`}))))),
    el("div", {className: "btns"}, el("button", {textContent: "Close", onclick: () => d.close()})));
  d.showModal();
}
const ago = t => { const s = Date.now() / 1000 - t; return s < 90 ? "just now" : s < 5400 ? Math.round(s / 60) + " minutes ago" : s < 129600 ? Math.round(s / 3600) + " hours ago" : Math.round(s / 86400) + " days ago"; };
const sampler = new Audio();
function audition(k, button) {
  if (!sampler.paused && sampler.dataset.k === k) { sampler.pause(); return; }
  video.pause();
  sampler.src = "/sample?vibe=" + k; sampler.dataset.k = k;
  const clear = () => { for (const b of document.querySelectorAll(".hear")) b.replaceChildren(icon("play")); };
  clear(); button.replaceChildren(icon("stop"));
  sampler.onended = sampler.onpause = clear;
  sampler.play().catch(() => { clear(); });
}

// How long the cuts of each style run against each other: the picture of a style is its own rhythm
const BEAT = [3, 2, 2, 3, 1, 1, 2, 4, 2, 1, 1, 3, 2, 2, 3];
function rhythm(pace, url) {
  const n = Math.round(8 / pace ** 2.4), run = BEAT.slice(0, n), all = run.reduce((a, b) => a + b, 0);
  let at = 0;
  return el("div", {className: "rhythm"}, ...run.map(w => { const x = at / (all - w) * 100; at += w;
    return el("i", {style: {flex: w, backgroundImage: `url("${url}")`, backgroundSize: `${all / w * 100}% auto`, backgroundPosition: `${x}% 45%`}}); }));
}
const best = () => P.cuts.reduce((a, b) => b.score > a.score && !gone(b) ? b : a);
const shortName = f => f.split("/").pop().replace(/\.\w+$/, "");
const FORMATS = {"16:9": "Widescreen", "9:16": "Phone", "1:1": "Square", "4:5": "Feed"};
// The reel as a list of facts about it. Each opens to change it.
const REEL = {
  style: ["Style", () => opt.styles[making.style || P.style].label, () => [
    el("div", {className: "styles"}, ...Object.entries(opt.styles).map(([k, v]) => { const c = best();
      return el("button", {"aria-pressed": k === (making.style || P.style), onclick: () => remake({style: k})}, rhythm(v.pace * {clean: 1.06, chill: .94}[k] || v.pace, lookOf(c, v.look)), el("b", {textContent: v.label}), el("span", {textContent: v.about})); })),
    hint("A style sets the cutting, music, colour and joins together. Locked cuts stay."),
    el("div", {className: "btns"}, el("button", {title: "Same style, with other good moments, new music and new joins", onclick: () => remake({seed: Math.floor(Math.random() * 1e6)})}, "Another take"), el("button", {onclick: attempt(versions)}, "Earlier versions…")),
  ]],
  length: ["Length", () => mmss(total()), () => [
    el("div", {className: "seg"}, ...[15, 30, 45, 60, 90].map(s => el("button", {textContent: mmss(s), "aria-pressed": wanted() === s, onclick: () => remake({length: s})}))),
    state.short > total() + 1 && !making.length ? el("div", {className: "note"}, `There are about ${Math.round(total())} seconds of good moments here, so the reel stops there.`,
      el("button", {textContent: `Fill ${mmss(state.short)} anyway`, onclick: () => remake({length: state.short, fill: true})})) : null,
  ]],
  format: ["Shape", () => `${FORMATS[P.aspect]} ${P.aspect}`, () => [
    el("div", {className: "seg"}, ...opt.aspects.map(a => { const [w, h] = a.split(":").map(Number), k = 13 / Math.max(w, h);
      return el("button", {title: FORMATS[a], "aria-pressed": a === P.aspect, onclick: () => { change(p => p.aspect = a); drawPane(); }}, el("i", {style: {width: w * k + "px", height: h * k + "px"}}), a); })),
    el("p", {className: "hint", textContent: "The crop follows whoever is in the picture.", style: {marginTop: "8px"}}),
  ]],
  music: ["Music", () => P.music.mode === "none" ? "None" : P.music.mode === "file" ? shortName(P.music.path) : opt.vibes[P.music.vibe].label, () => {
    const m = P.music, mine = m.mode === "file";
    return [
      hint("Written for this reel, to its exact length, and yours to share."),
      el("div", {}, ...Object.entries(opt.vibes).map(([k, v]) => el("div", {className: "vibe" + (m.mode === "original" && m.vibe === k ? " on" : "")},
        el("button", {className: "hear", title: "Hear a few seconds", "aria-label": "Hear " + v.label, onclick: e => audition(k, e.currentTarget)}, icon("play")),
        el("button", {className: "pick", onclick: () => { sampler.pause(); reshape(p => Object.assign(p.music, {mode: "original", vibe: k})); drawPane(); }}, el("b", {textContent: v.label}), el("span", {textContent: v.about[0].toUpperCase() + v.about.slice(1)}))))),
      el("div", {className: "btns"}, el("button", {disabled: m.mode !== "original", onclick: () => change(p => p.music.seed = Math.floor(Math.random() * 1e6))}, "New tune"),
        opt.dialog ? el("button", {"aria-pressed": mine, textContent: "Your own song…", onclick: attempt(async () => { const path = await choose("song"); if (path) { song(path); drawPane(); } })}) : null,
        el("button", {textContent: "No music", "aria-pressed": m.mode === "none", onclick: () => { change(p => p.music.mode = "none"); drawPane(); }})),
      opt.dialog ? null : el("div", {className: "row"}, el("label", {textContent: "Your song"}), el("input", {value: mine ? m.path : "", placeholder: "Path to a song", "aria-label": "Song path", onchange: e => { song(e.target.value); drawPane(); }})),
      mine ? el("div", {className: "row"}, el("label", {textContent: "Start at (s)"}), el("input", {type: "number", min: 0, step: 1, value: m.start, "aria-label": "Start at, in seconds", onchange: e => reshape(p => p.music.start = Math.max(0, +e.target.value || 0))})) : null,
      slider("Music", m.volume, 0, 1.5, .05, pct, v => change(p => p.music.volume = v, {group: "mv"})),
      slider("Clip sound", P.clip_audio, 0, 1.5, .05, pct, v => change(p => p.clip_audio = v, {group: "cv"})),
      hint("Music dips by itself for laughter and voices."),
    ];
  }],
  colour: ["Colour", () => P.look[0].toUpperCase() + P.look.slice(1), () => {
    const c = selected() || P.cuts[Math.floor(P.cuts.length / 2)];
    return [
      el("div", {className: "looks"}, ...opt.looks.map(k => el("button", {className: "look", "aria-pressed": k === P.look, onclick: () => { change(p => p.look = k); drawPane(); }},
        el("div", {style: {backgroundImage: `url("${lookOf(c, k)}")`}}), k[0].toUpperCase() + k.slice(1)))),
      slider("Strength", P.look_amount, 0, 1.5, .05, pct, v => change(p => p.look_amount = v, {group: "look"})),
      slider("Beat kick", P.punch, 0, .12, .005, v => Math.round(v * 1000) / 10 + "%", v => change(p => p.punch = v, {group: "punch"})),
      el("label", {className: "check"}, el("input", {type: "checkbox", checked: P.auto_colour, onchange: e => change(p => p.auto_colour = e.target.checked)}), "Balance every clip"),
      hint("Evens out exposure and white balance, and brings the reds back underwater."),
    ];
  }],
  words: ["Title", () => P.title || "None", () => [
    text("Title", P.title, v => change(p => p.title = v, {group: "title"}), "No title"),
    text("Subtitle", P.subtitle, v => change(p => p.subtitle = v, {group: "sub"}), "No subtitle"),
    /\p{Extended_Pictographic}/u.test(P.title + P.subtitle) ? hint("Emoji are left out of the video: the title lettering has none.") : null,
    select("Lettering", P.lettering, {...opt.lettering, auto: "Match the style"}, v => change(p => p.lettering = v)),
  ]],
  trip: ["GPS", () => state.trip && state.trip.clips && (state.trip.top > 2.5 || state.trip.km > .3) ? speedOf(state.trip.top) + " top speed" : null, () => [trip()]],
  ending: ["Ending", () => P.logo ? "Glass butterfly" : "Last shot", () => [
    el("label", {className: "check"}, el("input", {type: "checkbox", checked: P.logo, onchange: e => change(p => p.logo = e.target.checked)}), "End with the glass butterfly"),
  ]],
};
const PANES = {
  reel: ["Reel", () => [
    state.skipped && state.skipped.length ? el("div", {className: "note"}, `${state.skipped.length} ${state.skipped.length === 1 ? "file" : "files"} couldn't be read and ${state.skipped.length === 1 ? "was" : "were"} left out: ${state.skipped.slice(0, 4).join(", ")}${state.skipped.length > 4 ? "…" : ""}`) : null,
    ...Object.entries(REEL).map(([k, [name, now, body]]) => { const v = now(); if (v == null) return null;
      return el("div", {className: "fact" + (k === fact ? " open" : "")}, el("button", {"aria-expanded": k === fact, onclick: () => { fact = k === fact ? "" : k; drawPane(); }}, el("span", {textContent: name}), el("b", {textContent: v})),
        k === fact ? el("div", {}, ...body().filter(Boolean)) : null); }),
  ]],
  cut: ["Cut", () => {
    const c = selected();
    if (!c) return [hint("Click a cut in the timeline to trim it, swap it or change how it joins.")];
    const i = P.cuts.indexOf(c), its = p => p.cuts.find(x => x.id === c.id) || {}, set = (k, v, g) => change(p => its(p)[k] = v, {group: g && g + c.id});
    const m = moments.find(x => x.source === c.source);
    return [
      hint(`${c.source}, from ${mmss(c.start)}`),
      gone(c) ? el("div", {className: "note bad"}, "This clip is no longer in the folder. Put it back, or swap or remove this cut.") : null,
      c.kind === "video" && m ? film(c, i, m.length) : null,
      c.kind === "video" ? hint("Drag the frame to choose the moment.") : null,
      el("div", {className: "btns"},
        el("button", {onclick: () => { drawer = "moments"; render(); }}, icon("swap"), "Swap"),
        opt.search ? el("button", {title: "Find moments that look like this one", onclick: () => alike(c)}, icon("search"), "More like this") : null,
        el("button", {title: "A locked cut stays when you change style", onclick: toggleLock}, icon(c.locked ? "lock" : "open"), c.locked ? "Locked" : "Lock"),
        el("button", {onclick: duplicate}, icon("copy"), "Duplicate"),
        el("button", {onclick: () => removeCut(c.id)}, icon("bin"), "Remove")),
      slider("Length", c.dur, .5, 8, .1, v => v.toFixed(1) + "s", v => { send.snap = true; set("dur", v, "dur"); }),
      c.kind === "video" ? slider("Speed", c.speed, .25, 4, .05, v => v.toFixed(2) + "×", v => set("speed", v, "speed")) : null,
      c.kind === "video" ? select("Speed ramp", c.ramp, {none: "None", in: "Rush in", out: "Rush out", punch: "Rush in and out"}, v => set("ramp", v)) : null,
      i ? select("Joins with", c.transition, NAMES, v => change(p => Object.assign(its(p), {transition: v, tdur: {cut: 0, fade: .55, dip: .9, leak: .8}[v] ?? .42}))) : null,
      select("Camera", c.move, {none: "Still", in: "Push in", out: "Pull out", left: "Drift left", right: "Drift right"}, v => set("move", v)),
      select("Framing", c.fit, {auto: "Automatic", fill: "Fill and follow", fit: "Show everything"}, v => set("fit", v)),
      c.kind === "video" ? slider("Level", c.roll, -15, 15, .5, v => v.toFixed(1) + "°", v => change(p => Object.assign(its(p), {roll: v, sway: []}), {group: "roll" + c.id})) : null,
      c.kind === "video" ? slider("Sound", c.volume, 0, 3, .1, pct, v => set("volume", v, "vol")) : null,
      text("Caption", c.text, v => set("text", v, "text"), "None"),
      hint(reasons(c.why) ? "Picked for " + reasons(c.why) + "." : ""),
      el("div", {className: "btns"}, ...[["good", "Good", "up"], ["dull", "Dull", "down"], ["unusable", "Never use", "no"]].map(([l, t, ic]) =>
        el("button", {title: "Butterfly can learn from this (butterfly-train)", onclick: attempt(async () => {
          await api("/api/label", c.kind === "photo" ? {clip: c.source, label: l} : {clip: c.source, start: +c.start.toFixed(2), end: +(c.start + spanOf(c)).toFixed(2), label: l, note: "from the app"});
          toast("Noted", true);
          if (l === "unusable" && P.cuts.length > 1) removeCut(c.id);
        })}, icon(ic), t))),
    ];
  }],
};
const DRAWERS = {
  moments: ["Moments", () => {
    const c = selected(), used = m => P.cuts.some(x => x.source === m.source && (m.kind === "photo" || (x.start < m.start + m.dur * .6 && x.start + spanOf(x) > m.start + m.dur * .4)));
    let list = moments.filter(m => filter === "all" || (filter === "unused" ? !used(m) : m.kind === filter));
    if (sortBest) list = [...list].sort((a, b) => b.score - a.score);
    const top = Math.max(...moments.map(m => m.score), .01);
    if (found) list = found.list;
    return [
      opt.search ? el("form", {className: "find", role: "search", onsubmit: e => { e.preventDefault(); seek(e.target.q.value); }}, icon("search"),
        el("input", {name: "q", value: found?.q || "", placeholder: "Describe a moment", "aria-label": "Search your footage", autocomplete: "off"}),
        found ? el("button", {type: "button", textContent: "Clear", onclick: () => { found = null; drawPane(); }}) : null) : null,
      found?.q === "" ? hint(list.length ? "Moments that look like the one you chose, closest first." : "Nothing else looks like the one you chose.") : found ? hint(!list.length ? `Nothing here looks like “${found.q}”.` : list[0].close === false ? `Nothing here clearly shows “${found.q}”. These come nearest.` : `Best matches for “${found.q}”, closest first.`) : null,
      hint(c ? `Click to swap it in for cut ${P.cuts.indexOf(c) + 1}. Use + to add it after.` : "Click a moment to add it."),
      found ? null : el("div", {className: "row"}, el("select", {"aria-label": "Show", onchange: e => { filter = e.target.value; drawPane(); }}, ...Object.entries({all: "All clips", unused: "Not in the reel", video: "Videos", photo: "Photos"}).map(([k, t]) => el("option", {value: k, textContent: t, selected: k === filter}))),
        el("button", {textContent: sortBest ? "Best first" : "By time", onclick: () => { sortBest = !sortBest; drawPane(); }})),
      el("div", {className: "grid"}, ...list.map(m => {
        const e = el("div", {className: "mom" + (used(m) ? " used" : ""), role: "button", tabIndex: 0, title: `${m.source} at ${mmss(m.start)}\n${reasons(m.why)}`, "aria-label": `${m.source} at ${mmss(m.start)}`},
          el("img", {loading: "lazy", src: thumb(m, m.start + m.dur / 2), alt: ""}), el("span", {className: "tag", textContent: m.kind === "photo" ? "Photo" : mmss(m.start)}),
          m.weak ? el("span", {className: "star", textContent: "Weak", title: "Nothing in this clip passed the quality checks. This is the best of it."}) : !found && m.score > .75 * top ? el("span", {className: "star", textContent: "★"}) : null,
          c ? el("button", {className: "add", textContent: "+", title: "Add after the selected cut", onclick: ev => { ev.stopPropagation(); useMoment(m, false); }}) : null);
        const go = () => useMoment(m, !!c);
        e.addEventListener("click", go);
        e.addEventListener("keydown", ev => { if (ev.target === e && (ev.key === "Enter" || ev.key === " ")) { ev.preventDefault(); ev.stopPropagation(); go(); } });
        if (m.kind === "video") {
          let timer;
          e.addEventListener("pointerenter", () => timer = setTimeout(() => e.insertBefore(el("video", {src: `/preview?source=${encodeURIComponent(m.source)}&start=${m.start}&dur=${m.dur}`, muted: true, loop: true, autoplay: true, playsInline: true}), e.children[1]), 180));
          e.addEventListener("pointerleave", () => { clearTimeout(timer); e.querySelector("video")?.remove(); });
        }
        return e;
      })),
    ];
  }],
  photos: ["Photos", () => {
    if (!shots) { loadShots(); return [hint("Looking for the best photographs in your videos…")]; }
    if (!shots.length) return [hint("No clip here holds still enough for a good photograph.")];
    return [
      hint("The best photographs hiding in your videos. Each is saved at full quality from the sharpest frame, levelled and balanced."),
      el("div", {className: "btns"}, el("button", {className: "primary", textContent: picked.size ? `Save ${picked.size} ${picked.size === 1 ? "photo" : "photos"}` : `Save all ${shots.length}`, onclick: e => keepShots(e.currentTarget, picked.size ? shots.filter((_, i) => picked.has(i)) : shots)}),
        picked.size ? el("button", {textContent: "Clear", onclick: () => { picked.clear(); drawPane(); }}) : null),
      el("div", {className: "grid"}, ...shots.map((m, i) => el("button", {className: "mom" + (picked.has(i) ? " used" : ""), "aria-pressed": picked.has(i), "aria-label": `Photo from ${m.source} at ${mmss(m.t)}`, onclick: () => { picked.has(i) ? picked.delete(i) : picked.add(i); drawPane(); }},
        el("img", {loading: "lazy", alt: "", src: thumb(m, m.t, 480)}), el("span", {className: "tag", textContent: picked.has(i) ? "Chosen" : mmss(m.t)})))),
    ];
  }],
};
let shots = null, picked = new Set();
const loadShots = attempt(async () => { shots = await api("/api/photos"); if (drawer === "photos") drawPane(); });
const keepShots = attempt(async (b, list) => {
  b.disabled = true; b.textContent = "Saving…";
  try {
    const r = await api("/api/photos", {items: list});
    toast(`Saved ${r.files.length} ${r.files.length === 1 ? "photo" : "photos"} in the Butterfly photos folder, next to your clips `, true, opt.dialog ? el("button", {textContent: "Show in Finder", onclick: () => api("/api/reveal", {still: r.files[0]})}) : "");
    picked.clear();
  } finally { drawPane(); }
});
let sortBest = true, found = null;
const seek = attempt(async q => {
  q = q.trim();
  if (!q) { found = null; drawPane(); return; }
  found = {q, list: await api("/api/search?q=" + encodeURIComponent(q))};
  drawPane();
});
const alike = attempt(async c => { found = {q: "", list: (await api(`/api/search?source=${encodeURIComponent(c.source)}&t=${(c.start + spanOf(c) / 2).toFixed(2)}`)).filter(m => m.source !== c.source || Math.abs(m.start - c.start) > 1)}; drawer = "moments"; render(); });
function film(c, i, length) {
  const n = 9, span = Math.min(spanOf(c), length), box = el("div", {className: "film"}, ...Array.from({length: n}, (_, k) => el("i", {style: {backgroundImage: `url("${thumb(c, (k + .5) / n * length, 160)}")`}})));
  const win = el("div", {className: "win", style: {left: 100 * c.start / length + "%", width: 100 * span / length + "%"}});
  box.append(win);
  box.addEventListener("pointerdown", e => {
    const r = box.getBoundingClientRect(), at = x => (x - r.left) / r.width * length;
    const grab = e.target === win ? at(e.clientX) - c.start : span / 2;
    let s = c.start;
    const move = ev => { s = clamp(at(ev.clientX) - grab, 0, Math.max(length - span - .1, 0)); win.style.left = 100 * s / length + "%"; };
    move(e);
    box.setPointerCapture(e.pointerId);
    box.onpointermove = move;
    box.onpointerup = () => { box.onpointermove = box.onpointerup = null; change(p => p.cuts[i].start = +s.toFixed(2)); };
  });
  return box;
}
const INPUTS = "button,input,select,[tabindex]";
function fill(box, nav, panes, now, pick) {                 // one of the two panels, keeping its scroll and the focus
  const onTab = $(nav).contains(document.activeElement), same = fill[box] === now, top = same ? $(box).scrollTop : 0, at = [...$(box).querySelectorAll(INPUTS)].indexOf(document.activeElement);
  $(nav).replaceChildren(...Object.entries(panes).map(([k, [name]]) => el("button", {textContent: k === "cut" && selected() ? `Cut ${P.cuts.indexOf(selected()) + 1}` : name, role: "tab", tabIndex: k === now ? 0 : -1, "aria-selected": k === now, onclick: () => pick(k)})));
  $(box).replaceChildren(...panes[now][1]().filter(Boolean));
  $(box).scrollTop = top;
  if (onTab) $(nav).querySelector("[aria-selected=true]").focus();
  else if (at >= 0 && same) $(box).querySelectorAll(INPUTS)[at]?.focus({preventScroll: true});
  fill[box] = now;
}
function drawPane() {
  fill("pane", "tabs", PANES, tab, k => { tab = k; drawPane(); });
  const was = $("drawer").hidden;
  $("drawer").hidden = !drawer;
  if (drawer) fill("found", "drawerTabs", DRAWERS, drawer, k => { drawer = k; drawPane(); });
  if (was !== !drawer) tell("drawer", {open: !!drawer});
}
const toggleDrawer = (which = "moments") => { drawer = drawer === which ? "" : which; drawPane(); };
const song = raw => { const path = raw.trim().replace(/^["']|["']$/g, ""); return path && reshape(p => Object.assign(p.music, {mode: "file", path, start: 0})); };
let making = {};                                            // what was just asked for, until it arrives
const wanted = () => { const n = making.length || (state.short > total() + 1 ? state.short : total()); return [15, 30, 45, 60, 90].find(s => Math.abs(n - s) < 3); };
const remake = attempt(async o => {
  if (!Object.keys(making).length) { undo.push(clone(P)); redo = []; }
  making = {...making, ...o};
  drawPane();
  try {
    if (sending) await deliver();
    await api("/api/make", {style: P.style, aspect: P.aspect, length: Math.round(state.short > total() + 1 ? state.short : P.length), keep: P.cuts.some(c => c.locked), ...making});
  } catch (e) { making = {}; drawPane(); throw e; }
  tick();
});

// ------------------------------------------------------------------ timeline by hand
$("track").addEventListener("pointerdown", e => {
  const box = e.target.closest(".cut");
  if (!box || e.button) return;
  const id = box.dataset.id, i = P.cuts.findIndex(c => c.id === id), c = P.cuts[i], W = $("track").clientWidth, T = total(), x0 = e.clientX;
  const resize = e.target.classList.contains("h"), front = e.target.classList.contains("in"), room = c.kind === "photo" ? 9 : c.start / c.speed;
  let moved = false, to = i, dur = c.dur, gap;
  box.setPointerCapture(e.pointerId);
  box.onpointermove = ev => {
    const dx = ev.clientX - x0;
    if (!moved && Math.abs(dx) < 4) return;
    moved = true;
    if (resize) {
      dur = clamp(c.dur + (front ? -dx : dx) / W * T, .5, front ? Math.min(12, c.dur + room) : 12);
      box.style.width = 100 * dur / T + "%";
      if (front) box.style.left = 100 * (startOf(i) + c.dur - dur) / T + "%";
      box.querySelector(".d").textContent = dur.toFixed(1) + "s";
    } else {
      box.classList.add("drag");
      box.style.transform = `translateX(${dx}px)`;
      const t = (ev.clientX - $("track").getBoundingClientRect().left) / W * T;
      to = P.cuts.findIndex((_, k) => t < startOf(k) + P.cuts[k].dur / 2);
      if (to < 0) to = P.cuts.length;
      gap = gap || $("track").appendChild(el("div", {className: "gap"}));
      gap.style.left = 100 * startOf(to) / T + "%";
    }
  };
  box.onpointerup = box.onpointercancel = () => {
    box.onpointermove = box.onpointerup = box.onpointercancel = null;
    if (sel !== id || !moved) { sel = id; tab = "cut"; }
    if (!moved) { video.currentTime = Math.min(landing(i), video.duration || 0); render(); return; }
    if (resize) reshape(p => { if (front && c.kind === "video") p.cuts[i].start = +Math.max(c.start + (c.dur - dur) * c.speed, 0).toFixed(2); p.cuts[i].dur = +dur.toFixed(2); });
    else if (to !== i && to !== i + 1) reshape(p => { const [x] = p.cuts.splice(i, 1); p.cuts.splice(to > i ? to - 1 : to, 0, x); });
    render();
  };
});
$("ruler").addEventListener("pointerdown", e => {
  const go = ev => { const r = $("track").getBoundingClientRect(); video.currentTime = clamp((ev.clientX - r.left) / r.width, 0, .999) * (video.duration || 0); drawHead(); };
  go(e); $("ruler").setPointerCapture(e.pointerId);
  $("ruler").onpointermove = go; $("ruler").onpointerup = () => $("ruler").onpointermove = null;
});
const play = () => video.paused ? video.play().catch(() => {}) : video.pause();
$("play").onclick = play; video.onclick = play;
const bigPlay = () => $("bigplay").classList.toggle("on", video.paused && video.currentTime < .05);      // only at the start
video.onplay = video.onpause = () => { $("play").replaceChildren(icon(video.paused ? "play" : "pause")); document.body.classList.toggle("playing", !video.paused); bigPlay(); if (!video.paused) sampler.pause(); $("play").setAttribute("aria-label", video.paused ? "Play" : "Pause"); };
video.onended = () => { video.currentTime = 0; drawHead(); };      // back to the title, not a black picture
video.addEventListener("seeked", bigPlay);
$("bigplay").onclick = play;
for (const [id, ic] of Object.entries({play: "play", bigplay: "play", undo: "undo", redo: "redo", full: "full", split: "split", still: "still"})) $(id).replaceChildren(icon(ic));
function splitHere() {
  let t = video.currentTime;
  const i = P.cuts.findIndex(c => { if (t < c.dur) return true; t -= c.dur; return false; }), c = P.cuts[i];
  if (!c || t < .4 || c.dur - t < .4) return toast("Move the playhead further inside a cut to split it");
  if (c.ramp !== "none") return toast("Turn off this cut's speed ramp before splitting it");
  const n = {...clone(c), id: newId(), start: +(c.kind === "photo" ? 0 : c.start + t * c.speed).toFixed(3), dur: +(c.dur - t).toFixed(3), transition: "cut", tdur: 0, text: "", focus: [], sway: []};
  change(p => { p.cuts[i].dur = +t.toFixed(3); p.cuts.splice(i + 1, 0, n); });
  sel = n.id; render();
}
$("split").onclick = splitHere;
const takeStill = attempt(async () => {
  video.pause(); toast("Saving the photo…", true);
  const r = await api("/api/still", {t: video.currentTime});
  toast("Saved " + r.file + " in Butterfly photos ", true, opt.dialog ? el("button", {textContent: "Show in Finder", onclick: () => api("/api/reveal", {still: r.file})}) : "");
});
$("still").onclick = takeStill;
$("zoom").oninput = () => { const lane = $("lane"), at = video.duration ? video.currentTime / video.duration : 0; $("inner").style.width = $("zoom").value * 100 + "%"; lane.scrollLeft = at * $("inner").clientWidth - lane.clientWidth / 2; drawWave(); drawHead(); clearTimeout(drawLane.later); drawLane.later = setTimeout(drawLane, 180); };
function shortcuts() {
  const d = $("dlg"), rows = {"Space": "Play or pause", "← →": "Previous or next cut", "⌥← ⌥→": "Move the selected cut", "S": "Split the cut at the playhead", "P": "Save the picture as a photo", "Delete": "Remove the selected cut", "⌘Z": "Undo", "⇧⌘Z": "Redo", "M": "Show or hide your footage", "Esc": "Let go of the cut", "F": "Full screen", "?": "This list"};
  d.replaceChildren(el("h2", {textContent: "Keyboard shortcuts"}), el("dl", {className: "keys"}, ...Object.entries(rows).flatMap(([k, v]) => [el("dt", {textContent: k}), el("dd", {textContent: v})])), el("div", {className: "btns"}, el("button", {textContent: "Close", onclick: () => d.close()})));
  d.showModal();
}
let wave = [], waveKey = "";
async function loadWave() {
  const key = JSON.stringify([P.music, total().toFixed(2)]);
  if (key === waveKey) return;
  waveKey = key;
  try { wave = await api("/api/wave"); } catch { wave = []; }
  drawWave();
}
function drawWave() {                                       // one shape, like a wing seen edge on, with the beats along its spine
  const c = $("wave"), w = c.clientWidth, h = 38, r = devicePixelRatio || 1, css = getComputedStyle(document.documentElement), g = c.getContext("2d");
  c.width = w * r; c.height = h * r; g.scale(r, r);
  if (!w || !P) return;
  const n = Math.min(wave.length, Math.floor(w / 3)), vol = Math.min(P.music.volume, 1), mid = h / 2;
  const at = i => { const a = Math.floor(i / n * wave.length), b = Math.max(Math.floor((i + 1) / n * wave.length), a + 1); return Math.max(.6, wave.slice(a, b).reduce((x, y) => x + y, 0) / (b - a) * vol * (mid - 2)); };
  const paint = document.createElement("i"); paint.style.color = "var(--trip)"; document.body.append(paint);
  g.fillStyle = getComputedStyle(paint).color; paint.remove();
  if (n > 1) {
    g.beginPath(); g.moveTo(0, mid);
    for (let i = 0; i < n; i++) g.lineTo((i + .5) * w / n, mid - at(i));
    g.lineTo(w, mid);
    for (let i = n - 1; i >= 0; i--) g.lineTo((i + .5) * w / n, mid + at(i));
    g.fill();
  }
  g.fillStyle = css.getPropertyValue("color-scheme") && matchMedia("(prefers-color-scheme: dark)").matches ? "#1a201e" : "#eef1ec";
  const T = total() || 1;
  (state.beats || []).filter(b => b < T).forEach((b, i) => { const s = i % 4 ? 1.1 : 2; g.beginPath(); g.arc(b / T * w, mid, s, 0, 7); g.fill(); });
}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => drawWave());
addEventListener("resize", () => { if (P && !$("editor").hidden) { drawLane(); drawWave(); } });
$("full").onclick = () => document.fullscreenElement ? document.exitFullscreen() : $("screen").requestFullscreen();
(function loop() { if (!$("editor").hidden) drawHead(); requestAnimationFrame(loop); })();
document.addEventListener("keydown", e => {
  if ($("editor").hidden || $("dlg").open) return;
  const typing = /INPUT|SELECT|TEXTAREA/.test(e.target.tagName) && e.target.type !== "range" && e.target.type !== "checkbox";
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z" && !typing) { e.preventDefault(); e.shiftKey ? travel(redo, undo) : travel(undo, redo); return; }
  const i = P ? P.cuts.findIndex(c => c.id === sel) : -1;
  if (e.altKey && !typing && i >= 0 && (e.key === "ArrowLeft" || e.key === "ArrowRight")) {
    e.preventDefault();
    const j = i + (e.key === "ArrowRight" ? 1 : -1);
    if (j >= 0 && j < P.cuts.length) reshape(p => { const [x] = p.cuts.splice(i, 1); p.cuts.splice(j, 0, x); });
    return;
  }
  if (typing || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === " " && e.target.tagName !== "BUTTON") { e.preventDefault(); play(); }
  else if (e.key === "Enter" && e.target.classList.contains("cut")) { sel = e.target.dataset.id; tab = "cut"; render(); }
  else if (e.target.type === "range") return;
  else if (e.target.getAttribute("role") === "tab" && e.key.startsWith("Arrow")) { e.preventDefault(); const next = e.target.nextElementSibling || e.target.previousElementSibling; next?.click(); }
  else if ((e.key === "Backspace" || e.key === "Delete") && i >= 0) { e.preventDefault(); removeCut(sel); }
  else if ((e.key === "ArrowRight" || e.key === "ArrowLeft") && P) {
    e.preventDefault();
    const j = clamp(i + (e.key === "ArrowRight" ? 1 : -1), 0, P.cuts.length - 1);
    sel = P.cuts[j].id; video.currentTime = landing(j); tab = "cut"; render();
  } else if (e.key === "f") $("full").click();
  else if (e.key === "s") splitHere();
  else if (e.key === "p") takeStill();
  else if (e.key === "m") toggleDrawer();
  else if (e.key === "Escape" && sel) { sel = null; tab = "reel"; render(); }
  else if (e.key === "?") shortcuts();
});
$("undo").onclick = () => travel(undo, redo); $("redo").onclick = () => travel(redo, undo);

// ------------------------------------------------------------------ export and opening
let exporting = null;                                       // {at: when it began, n: exports finished before it}; outlives a reload
try { exporting = JSON.parse(sessionStorage.getItem("export")); } catch { /* private window */ }
const keepExport = x => { exporting = x; try { x ? sessionStorage.setItem("export", JSON.stringify(x)) : sessionStorage.removeItem("export"); } catch { /* private window */ } };
const exportShare = share => { if (share !== exportShare.now) tell("progress", {share: exportShare.now = share}); };      // for the Dock, and for the question before quitting; -1 when there is none
$("export").onclick = () => {
  const d = $("dlg"), shapes = new Set([P.aspect]);
  let res = 1080;
  const names = {"16:9": "TV, YouTube", "9:16": "Reels, TikTok", "1:1": "Square", "4:5": "Instagram"};
  const go = el("button", {className: "primary", textContent: "Export", onclick: () => { d.close(); keepExport({at: Date.now(), n: state.finished}); exportShare(0); attempt(async () => { try { if (sending) await deliver(); await api("/api/export", {res, aspects: opt.aspects.filter(a => shapes.has(a))}); } catch (e) { keepExport(null); exportShare(-1); throw e; } tick(); })(); }});
  const size = el("p", {className: "hint"});
  const say = () => { const n = shapes.size, mb = total() * (res > 1080 ? 55 : 18) / 8 * n; go.disabled = !n; go.textContent = n > 1 ? `Export ${n} videos` : "Export"; size.textContent = `${mmss(total())}${n > 1 ? " each" : ""}, roughly ${Math.max(Math.round(mb / 5) * 5, 5)} MB${n > 1 ? " in all" : ""}. Saved next to your clips.`; };
  const quality = [[1080, "Full HD"], [2160, "4K"]], c = selected() || P.cuts[0];
  d.className = "";
  d.replaceChildren(el("h2", {textContent: "Export"}),
    el("div", {className: "shapes"}, ...opt.aspects.map(a => { const [w, h] = a.split(":").map(Number), k = 62 / Math.max(w, h);
      return el("button", {className: "shape", "aria-pressed": shapes.has(a), onclick: e => { shapes.has(a) ? shapes.delete(a) : shapes.add(a); e.currentTarget.setAttribute("aria-pressed", shapes.has(a)); say(); }},
        el("i", {style: {width: w * k + "px", height: h * k + "px", backgroundImage: `url("${lookOf(c, P.look)}")`}}), el("b", {textContent: a}), el("span", {textContent: names[a]})); })),
    el("div", {className: "row", style: {marginTop: "16px"}}, el("label", {textContent: "Quality"}), el("div", {className: "seg", style: {width: "180px"}}, ...quality.map(([v, t]) => el("button", {textContent: t, "aria-pressed": v === res, onclick: e => { res = v; for (const x of e.currentTarget.parentNode.children) x.setAttribute("aria-pressed", x === e.currentTarget); say(); }})))),
    size, el("div", {className: "btns end"}, el("button", {textContent: "Cancel", onclick: () => d.close()}), go));
  say(); d.showModal(); go.focus();                        // not the first shape, which would look chosen
};
function finished(files) {
  const d = $("dlg"), v = el("video", {src: "/exported.mp4?i=0&v=" + Date.now(), controls: true, playsInline: true});
  video.pause();
  d.className = "big";
  tell("exported", {files, title: P?.title || ""});
  d.replaceChildren(v,
    files.length > 1 ? el("div", {className: "btns"}, ...files.map((f, i) => el("button", {textContent: f.split("/").pop(), "aria-pressed": i === 0, onclick: e => { for (const b of e.currentTarget.parentNode.children) b.setAttribute("aria-pressed", b === e.currentTarget); v.src = `/exported.mp4?i=${i}&v=${Date.now()}`; v.play().catch(() => {}); }}))) : hint(files[0].split("/").pop()),
    el("div", {className: "btns end"}, opt.dialog ? el("button", {textContent: "Show in Finder", onclick: () => api("/api/reveal", {})}) : null,
      shell ? el("button", {textContent: "Share…", onclick: e => { const b = e.currentTarget.getBoundingClientRect(); tell("share", {files, x: b.left, y: b.top, w: b.width, h: b.height}); }}) : null, el("button", {className: "primary", textContent: "Done", onclick: () => { v.pause(); d.close(); }})));
  if (!d.open) d.showModal();
}
const open_ = attempt(async folder => { homeOpen = false; await api("/api/open", {folder}); P = null; undo = []; redo = []; sel = null; making = {}; localRev = -1; shownDraft = -1; opening = true; tick.error = ""; tick.files = ""; video.pause(); video.removeAttribute("src"); video.load(); await tick(); });
$("busyBack").onclick = attempt(async () => { await api("/api/close", {}); opening = false; P = null; homeOpen = true; await home(); });
let opening = false;
const choose = async what => shell ? await tell("choose", {what}) : (await api("/api/choose", {what})).path;
const newReel = attempt(async () => { const path = await choose("folder"); if (path) open_(path); });
$("openForm").onsubmit = e => { e.preventDefault(); if ($("path").value.trim()) open_($("path").value.trim()); };
$("footage").onclick = () => toggleDrawer();
$("folderBtn").onclick = () => { video.pause(); homeOpen = true; home(); };
let homeOpen = false;
const hue = h => { if (h === hue.now) return; hue.now = h; document.documentElement.style.setProperty("--h", h); drawWave(); };
async function home() {
  opt = await api("/api/options");
  $("openForm").hidden = opt.dialog || !!shell;
  const cards = opt.recent.map(r => el("div", {className: "pinned" + (r.shots ? "" : " empty"), style: r.hue == null ? {} : {"--h": r.hue}},
    el("button", {className: "reel", title: r.path, onclick: () => { homeOpen = false; P && r.path === P.folder ? tick() : open_(r.path); }},
      Wings.draw(r.shots || 4, r.shots ? {src: `/wings?i=${r.i}&v=${Math.round(r.at)}`, n: r.shots} : null), el("b", {textContent: r.title || r.name}),
      el("span", {textContent: r.at ? `${r.cuts} ${r.cuts === 1 ? "shot" : "shots"} from ${r.clips} ${r.clips === 1 ? "clip" : "clips"}, ${mmss(r.length)}` : "No reel yet"}), el("span", {textContent: r.at ? `${r.style}, ${ago(r.at)}` : ""})),
    el("button", {className: "off", title: "Take off this list. The folder and your reel stay as they are.", "aria-label": `Take ${r.title || r.name} off this list`, textContent: "×", onclick: attempt(async () => { await api("/api/forget", {path: r.path}); await home(); })})));
  const fresh = el("div", {className: "pinned empty"}, el("button", {onclick: () => opt.dialog || shell ? newReel() : $("path").focus()}, Wings.draw(4), el("b", {textContent: cards.length ? "New reel" : "Choose a folder of clips"}),
    el("span", {textContent: shell ? "Choose a folder, or drop one here" : cards.length ? "From a folder of clips" : "Butterfly watches them and cuts a reel to music"}), cards.length ? null : el("span", {textContent: "Nothing leaves this Mac, and your files are never changed"})));
  $("recent").className = cards.length < 3 ? "few" : "";
  $("recent").replaceChildren(fresh, ...cards);
  const near = state.inside || [];                         // a camera card keeps its clips in folders inside folders
  $("inside").hidden = !near.length;
  $("inside").replaceChildren(el("span", {textContent: "Videos found in"}), ...near.map(f => el("button", {textContent: f.split("/").pop(), title: f, onclick: () => open_(f)})));
  show("home");
}
const timeLeft = j => {                                    // while the clips are watched, once the pace is clear
  const was = timeLeft.seen || [], now = Date.now(), last = was[was.length - 1];
  if (j.kind !== "open" || timeLeft.folder !== state.folder || (last && j.share < last.share)) { timeLeft.seen = j.kind === "open" ? [{share: j.share, at: now}] : []; timeLeft.folder = state.folder; return ""; }
  timeLeft.seen = [...was, {share: j.share, at: now}].filter(x => now - x.at < 75e3);      // the recent pace: clips it knows already fly by
  const from = timeLeft.seen.find(x => x.share > 0) || last, spent = (now - from.at) / 1000, left = spent / (j.share - from.share) * (1 - j.share);
  return spent < 12 || j.share - from.share < .01 || left < 20 ? "" : left < 90 ? ", about a minute left" : `, about ${Math.round(left / 60)} minutes left`;
};
const show = id => {
  for (const x of ["home", "busy", "editor"]) $(x).hidden = x !== id;
  for (const x of ["folderBtn", "footage", "undo", "redo", "export"]) $(x).hidden = id !== "editor";
  if (id !== "editor") { $("reelName").textContent = id === "home" && opt.recent.length ? "Your reels" : ""; $("status").textContent = ""; document.body.classList.remove("playing"); }
  tell("screen", {name: id}); if (id === "editor" && P) { drawLane(); drawWave(); }
};

let ticking = false, again = false, timer;
async function tick() {
  if (ticking) { again = true; return; }
  ticking = true; clearTimeout(timer);
  try {
    state = await api("/api/state");
    if (tick.off) { tick.off = lost = false; $("toast").hidden = true; }
    if (state.folder && $("home").hidden) hue(state.hue);
    const j = state.job, busy = j.kind === "open" || (j.kind === "make" && !P) || (!state.project && state.queued.length);
    if (state.error && state.error !== tick.error) { toast(state.error); if (!state.project || opening) { homeOpen = !!state.project; opening = false; await home(); } }
    tick.error = state.error;
    if (state.project && !sending && state.folder && !busy && state.rev !== -1 && (localRev === -1 || state.rev === localRev || state.rev > localRev)) {
      if (state.job.kind !== "make" && !state.queued.includes("make")) making = {};
      const fresh = state.rev !== tick.rev, changed = JSON.stringify(P) !== JSON.stringify(state.project);
      P = state.project; agreed = clone(P); localRev = state.rev; tick.rev = state.rev;
      if (state.folder !== lastFolder || (!moments.length && state.moments)) { moments = await api("/api/moments"); lastFolder = state.folder; shots = null; found = null; picked.clear(); }
      if (shownDraft < 0) { video.classList.add("early"); video.style.aspectRatio = P.aspect.replace(":", "/"); }
      if (shownDraft < 0) video.poster = thumb(P.cuts[0], P.cuts[0].start + 1, 960);      // something to look at until the first preview
      if (!homeOpen && $("editor").hidden) { show("editor"); opening = false; }
      if (fresh || changed) { const typing = document.activeElement && /INPUT|SELECT/.test(document.activeElement.tagName); render(typing); }
      else if (drawLane.beats !== state.beats.length) drawLane();
      const t = JSON.stringify(state.trip); if (t !== tick.trip) { tick.trip = t; if (tab === "style" && !fresh) drawPane(); }
      if (drawLane.beats !== state.beats.length) drawWave(); drawLane.beats = state.beats.length;
    }
    if (busy || (opening && !state.project)) {
      if (!homeOpen) show("busy");
      if (j.kind === "open") { undo = []; redo = []; tab = "reel"; fact = "style"; drawer = ""; sel = null; }
      moments = []; lastFolder = "";
      const files = state.files || [], done = state.done || [];
      $("busyTitle").textContent = state.folder.split("/").pop();
      if (tick.files !== files.join()) { tick.files = files.join(); tick.filled = 0; tick.wings = files.length ? Wings.draw(files.length) : null; $("emerging").replaceChildren(tick.wings || Wings.draw(4)); }
      for (const w = tick.wings; w && tick.filled < done.length; tick.filled++) {      // a cell for every clip watched; with more clips than cells the newest shows
        const src = thumb({source: done[tick.filled]}, 3, 320), share = w.cells / files.length;
        if (share <= 1) w.fill(tick.filled % w.cells, src);
        else for (let i = Math.floor(tick.filled * share); i < Math.floor((tick.filled + 1) * share); i++) w.fill(i, src);
      }
      $("emerging").className = j.kind === "make" ? "cutting" : "empty";
      $("busyMsg").textContent = j.kind === "make" ? "Cutting your reel to music" : files.length && done.length ? `${done.length} of ${files.length} clips watched${timeLeft(j)}` : j.msg || "Opening the folder";
    } else if (!state.project && !state.folder && $("home").hidden) await home();
    const work = ["draft", "make", "export"].includes(j.kind);
    if (!sending && !work) lost = false;
    if (j.kind === "export") {
      const spent = (Date.now() - exporting?.at) / 1000, left = exporting && j.share > .08 ? spent / j.share * (1 - j.share) : 0;
      $("status").replaceChildren(`Exporting ${Math.round(100 * j.share)}%` + (left ? `, ${left < 60 ? Math.max(Math.round(left / 5) * 5, 5) + " s" : Math.round(left / 60) + " min"} left ` : " "), el("button", {textContent: "Cancel", onclick: () => api("/api/cancel", {})}));
    } else status();
    $("export").disabled = j.kind === "export";
    if (exporting && j.kind !== "export" && !state.queued.includes("export") && Date.now() - exporting.at > 600) {
      const done = state.finished > exporting.n;
      keepExport(null);
      if (done) finished(state.exports);
    }
    exportShare(j.kind === "export" ? j.share : exporting || state.queued.includes("export") ? 0 : -1);
    if (state.draft >= 0 && state.draft !== shownDraft && P) {
      const at = video.currentTime, playing = !video.paused;
      const first = shownDraft < 0;
            shownDraft = state.draft; loadWave(); video.classList.remove("early"); video.style.aspectRatio = "";
      video.src = "/draft.mp4?v=" + state.draft + "-" + Date.now();
      video.onloadedmetadata = () => { video.currentTime = Math.min(first ? 0 : at, Math.max(video.duration - .1, 0)); if (playing) video.play().catch(() => {}); };
    }
    timer = setTimeout(tick, work || busy || opening || sending ? 350 : 1500);
  } catch (e) {
    if (e.offline) { if (!tick.off) toast(e.message); tick.off = true; lost = true; status(); } else toast(e.message);
    timer = setTimeout(tick, 3000);
  } finally { ticking = false; if (again) { again = false; tick(); } }
}
// ------------------------------------------------------------------ the Mac app's menus, and its window
const inText = () => /INPUT|TEXTAREA/.test(document.activeElement?.tagName) && !/range|checkbox/.test(document.activeElement.type);
const editing = f => () => { if (P && !$("editor").hidden && !$("dlg").open) f(); };
window.butterfly = {
  open: path => open_(path), new: () => newReel(), reels: () => { if (!$("editor").hidden) $("folderBtn").click(); },
  hover: on => $("drop").hidden = !on, wide: on => document.documentElement.classList.toggle("wide", on),
  undo: () => inText() ? document.execCommand("undo") : editing(() => travel(undo, redo))(), redo: () => inText() ? document.execCommand("redo") : editing(() => travel(redo, undo))(), export: editing(() => { if (!$("export").disabled) $("export").click(); }),
  play: editing(play), split: editing(splitHere), still: editing(takeStill), duplicate: editing(() => duplicate()), remove: editing(() => { if (selected()) removeCut(sel); }), lock: editing(() => toggleLock()),
  moments: editing(() => toggleDrawer("moments")), photos: editing(() => toggleDrawer("photos")), take: editing(() => remake({seed: Math.floor(Math.random() * 1e6)})), versions: editing(attempt(versions)), shortcuts,
  swap: editing(() => { drawer = "moments"; drawPane(); }),
};
if (shell) {
  $("top").addEventListener("mousedown", e => { if (!e.button && !e.target.closest("button,input")) tell(e.detail === 2 ? "zoom" : "drag"); });
  $("track").addEventListener("contextmenu", e => { const box = e.target.closest(".cut"); e.preventDefault(); if (!box) return; sel = box.dataset.id; tab = "cut"; render(); tell("menu", {x: e.clientX, y: e.clientY, locked: !!selected().locked}); });
  document.addEventListener("contextmenu", e => { if (!/INPUT/.test(e.target.tagName)) e.preventDefault(); });
}
(async () => {
  opt = await api("/api/options");
  state = await api("/api/state");
  const failed = state.error && !state.project && !state.job.kind && !state.queued.length;
  if (!failed) tick.error = state.error;                   // already shown before this page was loaded
  if (!failed && (state.folder || state.queued.length || state.job.kind)) { opening = !state.project; tick(); } else { await home(); tick(); }
})().catch(e => toast(e.message));
