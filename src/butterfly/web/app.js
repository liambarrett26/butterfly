"use strict";
const $ = id => document.getElementById(id);
const el = (tag, props = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "style") Object.assign(e.style, v);
    else if (k in e && k !== "role" && k !== "list") e[k] = v;
    else e.setAttribute(k, v);
  }
  e.append(...kids.filter(x => x != null));
  return e;
};
const clone = x => JSON.parse(JSON.stringify(x));
const clamp = (x, a, b) => Math.min(Math.max(x, a), b);
const mmss = s => { s = Math.max(0, s || 0); return Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0"); };
const thumb = (c, t, w = 320) => `/thumb?source=${encodeURIComponent(c.source)}&t=${Math.max(0, t).toFixed(1)}&w=${w}`;

let opt, state = {}, P = null, moments = [], sel = null, tab = "style", undo = [], redo = [];
let sending = 0, localRev = -1, shownDraft = -1, sendTimer = 0, filter = "all", lastFolder = "";
const video = $("video");

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const d = await r.json().catch(() => ({error: "Butterfly stopped responding"}));
  if (!r.ok) throw new Error(d.error || r.statusText);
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
const selected = () => P && P.cuts.find(c => c.id === sel);
const spanOf = c => { // mirrors engine.source_span closely enough for display
  const w = Math.min(.45, c.dur * .4), extra = c.speed * 3 * w / 3;
  return c.dur * c.speed + (c.ramp === "punch" ? 2 : c.ramp === "none" ? 0 : 1) * extra;
};
function change(f, {group} = {}) {
  const before = clone(P);
  f(P);
  if (JSON.stringify(before) === JSON.stringify(P)) return;
  if (!group || change.group !== group) undo.push(before);
  change.group = group;
  clearTimeout(change.timer);
  change.timer = setTimeout(() => change.group = null, 900);
  if (undo.length > 100) undo.shift();
  redo = [];
  send();
  render(group);
}
function send() {
  sending++;
  clearTimeout(sendTimer);
  sendTimer = setTimeout(attempt(async () => {
    const n = sending;
    try {
      const r = await api("/api/project", {project: P, snap: $("snap").checked && send.snap});
      send.snap = false;
      localRev = r.rev;
    } finally { if (n === sending) sending = 0; }
    tick();
  }), 350);
}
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
const newId = () => Math.random().toString(16).slice(2, 10).padEnd(8, "0");
function fromMoment(m, dur) {
  return {source: m.source, kind: m.kind, start: m.start, dur: dur || (m.kind === "photo" ? 2 : Math.min(m.dur, 2.5)), speed: 1, ramp: "none", transition: "cut",
    tdur: 0, fit: "auto", focus: [], move: m.kind === "photo" ? "in" : "none", roll: 0, sway: [], turn: 0, grade: {}, volume: 1, text: "", score: m.score, why: m.why, locked: false, id: newId()};
}
function useMoment(m, replace) {
  const c = selected();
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
  $("folderBtn").textContent = "📁 " + P.folder.split("/").pop();
  $("folderBtn").title = P.folder + "\nOpen another folder";
  for (const b of $("aspect").children) b.setAttribute("aria-pressed", b.dataset.v === P.aspect);
  drawLane();
  if (!soft) drawPane();
}
const JOIN = {cut: "", fade: "◐", dip: "●", flash: "✦", whip: "»", whip_up: "⤒", zoom: "⊕", slide: "▸", leak: "☀"};
const NAMES = {cut: "Straight cut", fade: "Crossfade", dip: "Dip to black", flash: "Flash", whip: "Whip", whip_up: "Whip up", zoom: "Zoom through", slide: "Slide", leak: "Light leak"};
const SECTION = {intro: "Intro", build: "Build", main: "Main", break: "Break", final: "Finale", outro: "Outro"};
function drawLane() {
  const T = total() || 1, pc = x => 100 * x / T + "%";
  $("ruler").replaceChildren(
    ...(state.sections || []).map(s => el("div", {className: "sec", textContent: SECTION[s.name] || s.name,
      style: {left: pc(s.start), width: pc(s.end - s.start), background: `rgba(255,138,61,${.02 + .13 * s.energy})`}})),
    ...(state.beats || []).filter(b => b < T).map((b, i) => el("div", {className: "b" + (i % 4 ? "" : " d"), style: {left: pc(b)}})));
  const kids = [];
  let t = 0;
  P.cuts.forEach((c, i) => {
    const mid = c.start + spanOf(c) / 2;
    const e = el("div", {className: "cut" + (c.id === sel ? " sel" : ""), role: "option", tabIndex: 0, "aria-selected": c.id === sel,
      "aria-label": `Cut ${i + 1}, ${c.source}, ${c.dur.toFixed(1)} seconds`, title: `${c.source} at ${mmss(c.start)}${reasons(c.why) ? "\n" + reasons(c.why) : ""}`,
      style: {left: pc(t), width: `calc(${pc(c.dur)} - 3px)`, backgroundImage: `url("${thumb(c, mid)}")`}},
      el("span", {className: "d", textContent: c.dur.toFixed(1) + "s" + (c.speed !== 1 ? ` · ${+c.speed.toFixed(2)}×` : c.ramp !== "none" ? " · ramp" : "")}),
      el("span", {className: "l", textContent: (c.locked ? "🔒" : "") + (c.text ? "T" : "")}), el("i", {className: "h", title: "Drag to change the length"}));
    e.dataset.id = c.id;
    kids.push(e);
    if (i) kids.push(el("button", {className: "join" + (c.transition === "cut" ? " cutj" : ""), textContent: JOIN[c.transition], title: NAMES[c.transition],
      "aria-label": `Transition into cut ${i + 1}: ${NAMES[c.transition]}`, style: {left: pc(t)}, onclick: () => { sel = c.id; tab = "cut"; render(); }}));
    t += c.dur;
  });
  const focused = document.activeElement && document.activeElement.classList.contains("cut") ? document.activeElement.dataset.id : null;
  $("track").replaceChildren(...kids);
  if (focused) $("track").querySelector(`[data-id="${focused}"]`)?.focus();
  drawHead();
}
function drawHead() {
  const T = video.duration || total() || 1, w = $("track").clientWidth;
  $("head").style.left = 16 + w * clamp(video.currentTime / T, 0, 1) + "px";
  $("time").textContent = `${mmss(video.currentTime)} / ${mmss(total())}`;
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

const PANES = {
  style: ["Style", () => [
    h3("Style"), hint("Changes the cutting, music, colour and joins together. Locked cuts stay."),
    cards(opt.styles, P.style, k => remake({style: k})),
    h3("Length"),
    el("div", {className: "btns"}, ...[15, 30, 45, 60, 90].map(s => el("button", {textContent: s < 60 ? s + " s" : s / 60 + " min", "aria-pressed": Math.abs(P.length - s) < 3,
      className: Math.abs(total() - s) < 3 ? "primary" : "", onclick: () => remake({length: s})}))),
    el("div", {className: "btns"}, el("button", {textContent: "🎲 Try another take", title: "Same style, new music and joins", onclick: () => remake({seed: Math.floor(Math.random() * 1e6)})})),
    h3("Words"),
    text("Title", P.title, v => change(p => p.title = v, {group: "title"}), "No title"),
    text("Subtitle", P.subtitle, v => change(p => p.subtitle = v, {group: "sub"}), "No subtitle"),
    h3("Ending"),
    el("label", {className: "check"}, el("input", {type: "checkbox", checked: P.logo, onchange: e => change(p => p.logo = e.target.checked)}), "End with the glass butterfly"),
  ]],
  music: ["Music", () => {
    const m = P.music, mine = m.mode === "file";
    return [
      h3("Original soundtracks"), hint("Written for this reel, to its exact length, and yours to share."),
      cards(opt.vibes, m.mode === "original" ? m.vibe : "", k => reshape(p => Object.assign(p.music, {mode: "original", vibe: k}))),
      el("div", {className: "btns"}, el("button", {textContent: "🎲 New tune", disabled: m.mode !== "original", onclick: () => change(p => p.music.seed = Math.floor(Math.random() * 1e6))}),
        el("button", {textContent: "No music", className: m.mode === "none" ? "primary" : "", onclick: () => change(p => p.music.mode = "none")})),
      h3("Your own song"),
      el("div", {className: "row"}, el("input", {value: mine ? m.path : "", placeholder: "Path to a song", "aria-label": "Song path", onchange: e => song(e.target.value)}),
        opt.dialog ? el("button", {textContent: "Choose", onclick: attempt(async () => { const r = await api("/api/choose", {what: "song"}); if (r.path) song(r.path); })}) : null),
      mine ? el("div", {className: "row"}, el("label", {textContent: "Start at (s)"}), el("input", {type: "number", min: 0, step: 1, value: m.start, onchange: e => reshape(p => p.music.start = Math.max(0, +e.target.value || 0))})) : null,
      h3("Levels"),
      slider("Music", m.volume, 0, 1.5, .05, pct, v => change(p => p.music.volume = v, {group: "mv"})),
      slider("Clip sound", P.clip_audio, 0, 1.5, .05, pct, v => change(p => p.clip_audio = v, {group: "cv"})),
      hint("Music dips by itself for laughter and voices."),
    ];
  }],
  colour: ["Colour", () => {
    const c = selected() || P.cuts[0];
    const css = {natural: "none", sunny: "sepia(.18) saturate(1.3) contrast(1.06)", cinematic: "contrast(1.18) saturate(.85) hue-rotate(-6deg)", vivid: "saturate(1.5) contrast(1.14)", film: "sepia(.15) contrast(.9) brightness(1.06) saturate(.85)", mono: "grayscale(1) contrast(1.15)"};
    return [
      h3("Look"),
      el("div", {className: "looks"}, ...opt.looks.map(k => el("button", {className: "look", "aria-pressed": k === P.look, onclick: () => change(p => p.look = k)},
        el("div", {style: {backgroundImage: `url("${thumb(c, c.start + 1)}")`, filter: css[k]}}), el("span", {textContent: k[0].toUpperCase() + k.slice(1)})))),
      slider("Strength", P.look_amount, 0, 1.5, .05, pct, v => change(p => p.look_amount = v, {group: "look"})),
      h3("Automatic correction"),
      el("label", {className: "check"}, el("input", {type: "checkbox", checked: P.auto_colour, onchange: e => change(p => p.auto_colour = e.target.checked)}), "Balance every clip"),
      hint("Evens out exposure and white balance, and brings the reds back underwater."),
      h3("Movement"),
      slider("Beat kick", P.punch, 0, .12, .005, v => Math.round(v * 1000) / 10 + "%", v => change(p => p.punch = v, {group: "punch"})),
    ];
  }],
  cut: ["Cut", () => {
    const c = selected();
    if (!c) return [hint("Click a cut in the timeline to trim it, swap it or change how it joins.")];
    const i = P.cuts.indexOf(c), set = (k, v, g) => change(p => p.cuts[i][k] = v, {group: g && g + c.id});
    const m = moments.find(x => x.source === c.source);
    return [
      h3(`Cut ${i + 1} of ${P.cuts.length}`), hint(`${c.source} · ${mmss(c.start)}`),
      c.kind === "video" && m ? film(c, i, m.length) : null,
      c.kind === "video" ? hint("Drag the frame to choose the moment.") : null,
      el("div", {className: "btns"},
        el("button", {textContent: "⇄ Swap", onclick: () => { tab = "moments"; render(); }}),
        el("button", {textContent: c.locked ? "🔒 Locked" : "🔓 Lock", title: "A locked cut stays when you change style", onclick: () => { set("locked", !c.locked); drawPane(); }}),
        el("button", {textContent: "Duplicate", onclick: () => { const n = {...clone(c), id: newId()}; reshape(p => p.cuts.splice(i + 1, 0, n)); sel = n.id; render(); }}),
        el("button", {textContent: "Remove", onclick: () => removeCut(c.id)})),
      slider("Length", c.dur, .5, 8, .1, v => v.toFixed(1) + "s", v => { send.snap = true; set("dur", v, "dur"); }),
      c.kind === "video" ? slider("Speed", c.speed, .25, 4, .05, v => v.toFixed(2) + "×", v => set("speed", v, "speed")) : null,
      c.kind === "video" ? select("Speed ramp", c.ramp, {none: "None", in: "Rush in", out: "Rush out", punch: "Rush in and out"}, v => set("ramp", v)) : null,
      i ? select("Joins with", c.transition, NAMES, v => change(p => Object.assign(p.cuts[i], {transition: v, tdur: {cut: 0, fade: .55, dip: .9, leak: .8}[v] ?? .42}))) : null,
      select("Camera", c.move, {none: "Still", in: "Push in", out: "Pull out", left: "Drift left", right: "Drift right"}, v => set("move", v)),
      select("Framing", c.fit, {auto: "Automatic", fill: "Fill and follow", fit: "Show everything"}, v => set("fit", v)),
      c.kind === "video" ? slider("Level", c.roll, -15, 15, .5, v => v.toFixed(1) + "°", v => change(p => Object.assign(p.cuts[i], {roll: v, sway: []}), {group: "roll" + c.id})) : null,
      c.kind === "video" ? slider("Sound", c.volume, 0, 3, .1, pct, v => set("volume", v, "vol")) : null,
      text("Caption", c.text, v => set("text", v, "text"), "None"),
      hint(reasons(c.why) ? "Picked for " + reasons(c.why) + "." : ""),
      el("div", {className: "btns"}, ...[["good", "👍 Good"], ["dull", "👎 Dull"], ["unusable", "🚫 Never use"]].map(([l, t]) =>
        el("button", {textContent: t, title: "Butterfly can learn from this (butterfly-train)", onclick: attempt(async () => {
          await api("/api/label", c.kind === "photo" ? {clip: c.source, label: l} : {clip: c.source, start: +c.start.toFixed(2), end: +(c.start + spanOf(c)).toFixed(2), label: l, note: "from the app"});
          toast("Noted", true);
          if (l === "unusable" && P.cuts.length > 1) removeCut(c.id);
        })}))),
    ];
  }],
  moments: ["Moments", () => {
    const c = selected(), used = m => P.cuts.some(x => x.source === m.source && (m.kind === "photo" || (x.start < m.start + m.dur * .6 && x.start + spanOf(x) > m.start + m.dur * .4)));
    let list = moments.filter(m => filter === "all" || (filter === "unused" ? !used(m) : m.kind === filter));
    if (sortBest) list = [...list].sort((a, b) => b.score - a.score);
    const top = Math.max(...moments.map(m => m.score), .01);
    return [
      hint(c ? `Click to swap it in for cut ${P.cuts.indexOf(c) + 1}. Use + to add it after.` : "Click a moment to add it."),
      el("div", {className: "row"}, el("select", {"aria-label": "Show", onchange: e => { filter = e.target.value; drawPane(); }}, ...Object.entries({all: "Everything good", unused: "Not in the reel", video: "Videos", photo: "Photos"}).map(([k, t]) => el("option", {value: k, textContent: t, selected: k === filter}))),
        el("button", {textContent: sortBest ? "Best first" : "By time", onclick: () => { sortBest = !sortBest; drawPane(); }})),
      el("div", {className: "grid"}, ...list.map(m => {
        const e = el("div", {className: "mom" + (used(m) ? " used" : ""), role: "button", tabIndex: 0, title: `${m.source} at ${mmss(m.start)}\n${reasons(m.why)}`, "aria-label": `${m.source} at ${mmss(m.start)}`},
          el("img", {loading: "lazy", src: thumb(m, m.start + m.dur / 2), alt: ""}), el("span", {className: "tag", textContent: m.kind === "photo" ? "Photo" : mmss(m.start)}),
          m.score > .75 * top ? el("span", {className: "star", textContent: "★"}) : null,
          c ? el("button", {textContent: "+", title: "Add after the selected cut", style: {position: "absolute", right: "4px", top: "4px", padding: "0 8px", zIndex: 3}, onclick: ev => { ev.stopPropagation(); useMoment(m, false); }}) : null);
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
};
let sortBest = false;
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
function drawPane() {
  $("tabs").replaceChildren(...Object.entries(PANES).map(([k, [name]]) => el("button", {textContent: name, role: "tab", "aria-selected": k === tab, onclick: () => { tab = k; drawPane(); }})));
  const top = drawPane.tab === tab ? $("pane").scrollTop : 0;
  $("pane").replaceChildren(...PANES[tab][1]().filter(Boolean));
  $("pane").scrollTop = top;
  drawPane.tab = tab;
}
const song = path => path && reshape(p => Object.assign(p.music, {mode: "file", path: path.trim(), start: 0}));
const remake = attempt(async o => {
  undo.push(clone(P)); redo = [];
  clearTimeout(sendTimer); sending = 0;
  const own = P.music.mode === "original" || o.style ? {} : {music: P.music};
  if (P.cuts.some(c => c.locked)) await api("/api/project", {project: P, snap: false});
  await api("/api/make", {style: P.style, aspect: P.aspect, length: Math.round(P.length), title: P.title, ...own, ...(P.music.mode === "file" ? {music: P.music} : {}), keep: P.cuts.some(c => c.locked), ...o});
  localRev = -1;
  tick();
});

// ------------------------------------------------------------------ timeline by hand
$("track").addEventListener("pointerdown", e => {
  const box = e.target.closest(".cut");
  if (!box || e.button) return;
  const id = box.dataset.id, i = P.cuts.findIndex(c => c.id === id), c = P.cuts[i], W = $("track").clientWidth, T = total(), x0 = e.clientX;
  const resize = e.target.classList.contains("h");
  let moved = false, to = i, dur = c.dur, gap;
  box.setPointerCapture(e.pointerId);
  box.onpointermove = ev => {
    const dx = ev.clientX - x0;
    if (!moved && Math.abs(dx) < 4) return;
    moved = true;
    if (resize) {
      dur = clamp(c.dur + dx / W * T, .5, 12);
      box.style.width = 100 * dur / T + "%";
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
    if (sel !== id || !moved) { sel = id; if (tab !== "moments") tab = "cut"; }
    if (!moved) { video.currentTime = Math.min(startOf(i) + .05, video.duration || 0); render(); return; }
    if (resize) reshape(p => p.cuts[i].dur = +dur.toFixed(2));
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
video.onplay = video.onpause = () => { $("play").textContent = video.paused ? "▶" : "❚❚"; $("play").setAttribute("aria-label", video.paused ? "Play" : "Pause"); };
$("full").onclick = () => document.fullscreenElement ? document.exitFullscreen() : $("screen").requestFullscreen();
(function loop() { if (!$("editor").hidden) drawHead(); requestAnimationFrame(loop); })();
document.addEventListener("keydown", e => {
  if ($("editor").hidden || $("dlg").open) return;
  const typing = /INPUT|SELECT|TEXTAREA/.test(e.target.tagName) && e.target.type !== "range" && e.target.type !== "checkbox";
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z" && !typing) { e.preventDefault(); e.shiftKey ? travel(redo, undo) : travel(undo, redo); return; }
  if (typing || e.metaKey || e.ctrlKey || e.altKey) return;
  const i = P ? P.cuts.findIndex(c => c.id === sel) : -1;
  if (e.key === " " && e.target.tagName !== "BUTTON") { e.preventDefault(); play(); }
  else if (e.key === "Enter" && e.target.classList.contains("cut")) { sel = e.target.dataset.id; tab = "cut"; render(); }
  else if (e.target.type === "range") return;
  else if ((e.key === "Backspace" || e.key === "Delete") && i >= 0) { e.preventDefault(); removeCut(sel); }
  else if ((e.key === "ArrowRight" || e.key === "ArrowLeft") && P) {
    e.preventDefault();
    const j = clamp(i + (e.key === "ArrowRight" ? 1 : -1), 0, P.cuts.length - 1);
    sel = P.cuts[j].id; video.currentTime = startOf(j) + .05; if (tab !== "moments") tab = "cut"; render();
  } else if (e.key === "f") $("full").click();
});
$("undo").onclick = () => travel(undo, redo); $("redo").onclick = () => travel(redo, undo);

// ------------------------------------------------------------------ export and opening
$("export").onclick = () => {
  const d = $("dlg"), go = res => { d.close(); attempt(() => api("/api/export", {res}))(); exporting = true; setTimeout(tick, 200); };
  d.replaceChildren(el("h2", {textContent: "Export"}), hint(`${mmss(total())} · ${P.aspect} · saved next to your clips`),
    el("div", {className: "btns"}, el("button", {className: "primary", textContent: "Full HD", onclick: () => go(1080)}), el("button", {textContent: "4K", onclick: () => go(2160)}),
      el("div", {className: "grow"}), el("button", {className: "ghost", textContent: "Cancel", onclick: () => d.close()})));
  d.showModal();
};
let exporting = false;
const open_ = attempt(async folder => { homeOpen = false; await api("/api/open", {folder}); P = null; undo = []; redo = []; sel = null; localRev = -1; shownDraft = -1; opening = true; await tick(); });
let opening = false;
$("choose").onclick = attempt(async () => { const r = await api("/api/choose", {what: "folder"}); if (r.path) open_(r.path); });
$("openForm").onsubmit = e => { e.preventDefault(); if ($("path").value.trim()) open_($("path").value.trim()); };
$("folderBtn").onclick = () => { video.pause(); homeOpen = true; home(); };
let homeOpen = false;
async function home() {
  opt = await api("/api/options");
  $("choose").hidden = document.querySelector(".or").hidden = !opt.dialog;
  $("recent").replaceChildren(...(P ? [el("button", {textContent: "← Back to the edit", onclick: () => { homeOpen = false; tick(); }})] : []),
    ...opt.recent.map(p => el("button", {textContent: p.replace(/^\/(Users|home)\/[^/]+/, "~"), onclick: () => { homeOpen = false; open_(p); }})));
  show("home");
}
const show = id => { for (const x of ["home", "busy", "editor"]) $(x).hidden = x !== id; $("projbar").hidden = id !== "editor"; };

let ticking = false, again = false, timer;
async function tick() {
  if (ticking) { again = true; return; }
  ticking = true; clearTimeout(timer);
  try {
    state = await api("/api/state");
    const j = state.job, busy = j.kind === "open" || (j.kind === "make" && !P) || (!state.project && state.queued.length);
    if (state.error && state.error !== tick.error) { toast(state.error); if (!state.project) { homeOpen = false; opening = false; await home(); } }
    tick.error = state.error;
    if (state.project && !sending && state.folder && !busy && state.rev !== -1 && (localRev === -1 || state.rev === localRev || state.rev > localRev)) {
      const fresh = state.rev !== tick.rev, changed = JSON.stringify(P) !== JSON.stringify(state.project);
      P = state.project; localRev = state.rev; tick.rev = state.rev;
      if (state.folder !== lastFolder || (!moments.length && state.moments)) { moments = await api("/api/moments"); lastFolder = state.folder; }
      if (shownDraft < 0) video.poster = thumb(P.cuts[0], P.cuts[0].start + 1, 960);      // something to look at until the first preview
      if (!homeOpen && $("editor").hidden) { show("editor"); opening = false; }
      if (fresh || changed) { const typing = document.activeElement && /INPUT|SELECT/.test(document.activeElement.tagName); render(typing); }
      else drawLane.beats !== state.beats.length && drawLane();
      drawLane.beats = state.beats.length;
    }
    if (busy || (opening && !state.project)) {
      if (!homeOpen) show("busy");
      moments = []; lastFolder = "";
      $("busyTitle").textContent = j.kind === "make" ? "Cutting your reel" : "Watching your footage";
      $("busyBar").style.width = 100 * j.share + "%"; $("busyMsg").textContent = j.msg;
      const f = /^(?:Watching|Looking at) (.+)$/.exec(j.msg);
      if (f && f[1] !== tick.seen) { tick.seen = f[1]; $("busyThumb").style.backgroundImage = `url("${thumb({source: f[1]}, 3)}")`; }
    } else if (!state.project && !state.folder && $("home").hidden) await home();
    const work = ["draft", "make", "export"].includes(j.kind);
    $("veil").classList.toggle("on", work); $("veilBar").style.width = 100 * j.share + "%";
    $("veilMsg").textContent = {draft: "Updating preview", make: "Cutting your reel", export: "Exporting"}[j.kind] || "";
    $("status").textContent = j.kind === "export" ? `Exporting ${Math.round(100 * j.share)}%` : work ? "" : P ? "Saved" : "";
    $("export").disabled = j.kind === "export";
    if (exporting && j.kind !== "export" && !state.queued.includes("export")) {
      exporting = false;
      if (state.exported && !state.error) toast("Saved as " + state.exported.split("/").pop() + " ", true, opt.dialog ? el("button", {textContent: "Show in Finder", onclick: () => api("/api/reveal", {})}) : "");
    }
    if (state.draft >= 0 && state.draft !== shownDraft && P) {
      const at = video.currentTime, playing = !video.paused;
      shownDraft = state.draft;
      video.src = "/draft.mp4?v=" + state.draft + "-" + Date.now();
      video.onloadedmetadata = () => { video.currentTime = Math.min(at, Math.max(video.duration - .1, 0)); if (playing) video.play().catch(() => {}); };
    }
    timer = setTimeout(tick, work || busy || opening || sending ? 350 : 1500);
  } catch (e) {
    toast(e.message);
    timer = setTimeout(tick, 3000);
  } finally { ticking = false; if (again) { again = false; tick(); } }
}
(async () => {
  opt = await api("/api/options");
  $("aspect").replaceChildren(...opt.aspects.map(a => { const [w, h] = a.split(":").map(Number), k = 13 / Math.max(w, h);
    return el("button", {title: {"16:9": "Widescreen", "9:16": "Phone, Reels and Shorts", "1:1": "Square", "4:5": "Feed"}[a], onclick: () => change(p => p.aspect = a)}, el("i", {style: {width: w * k + "px", height: h * k + "px"}}), a); }));
  for (const b of $("aspect").children) b.dataset.v = b.textContent;
  state = await api("/api/state");
  if (state.folder || state.queued.length || state.job.kind) { opening = !state.project; tick(); } else { await home(); tick(); }
})().catch(e => toast(e.message));
