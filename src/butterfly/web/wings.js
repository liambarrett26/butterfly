"use strict";
// Every reel has its own butterfly: the shots fill the cells of its wings, clockwise from the top left.
// The outline is the LB mark, the same one that closes each film.
const Wings = (() => {
  const NS = "http://www.w3.org/2000/svg";
  // two bows on one spine, each a pair of curves from the body out and back, sampled finely so that cells can be cut from them
  const curve = (...segs) => { const out = [segs[0][0]]; for (const [p, q, r, t] of segs) for (let i = 1; i <= 14; i++) { const u = i / 14, v = 1 - u; out.push([0, 1].map(k => v ** 3 * p[k] + 3 * v * v * u * q[k] + 3 * v * u * u * r[k] + u ** 3 * t[k])); } return out; };
  const TOP = curve([[0, 0], [16, -2.5], [24, -4], [37, -6.5]], [[37, -6.5], [56, -11], [66, -28], [62, -42]], [[62, -42], [58.5, -55], [47, -58.5], [33, -56]], [[33, -56], [22, -54], [12, -52], [0, -50]]);
  const LOW = curve([[0, 50], [12, 48], [20, 46.5], [31, 44.5]], [[31, 44.5], [47, 41], [57, 27], [56, 13]], [[56, 13], [54.5, 0], [44, -7], [31, -5.5]], [[31, -5.5], [20, -3.5], [12, -2], [0, 0]]);
  const mirror = pts => pts.map(([x, y]) => [-x, y]);
  const path = pts => "M" + pts.map(p => p.map(n => +n.toFixed(1)).join(" ")).join("L") + "Z";
  const node = (tag, at = {}, ...kids) => { const e = document.createElementNS(NS, tag); for (const k in at) e.setAttribute(k, at[k]); e.append(...kids); return e; };
  let ids = 0;
  // lobes in the order the shots run; each with the angles (degrees, y down) its veins fan through from the body
  const LOBES = [{pts: mirror(TOP), from: -170, to: -90, x: 0}, {pts: TOP, from: -90, to: -10, x: 0}, {pts: LOW, from: -10, to: 90, x: 0}, {pts: mirror(LOW), from: 90, to: 190, x: 0}];
  const ray = (deg, r = 110) => [r * Math.cos(deg * Math.PI / 180), r * Math.sin(deg * Math.PI / 180)];
  const inside = ([x, y], pts) => { let c = false; for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) if ((pts[i][1] > y) !== (pts[j][1] > y) && x < (pts[j][0] - pts[i][0]) * (y - pts[i][1]) / (pts[j][1] - pts[i][1]) + pts[i][0]) c = !c; return c; };
  function cells(per) {
    const out = [];
    for (const lobe of LOBES) for (let k = 0; k < per; k++) {
      const step = (lobe.to - lobe.from) / per, a = lobe.from + k * step, b = a + step, pts = [];
      for (let g = a + .5; g < b; g += 4) for (let r = 4; r < 90; r += 3) { const q = ray(g, r); if (inside(q, lobe.pts)) pts.push(q); }
      const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]), pad = 2;
      out.push({lobe, wedge: [[0, 0], ray(a), ray((a + b) / 2, 130), ray(b)], box: [Math.min(...xs) - pad, Math.min(...ys) - pad, Math.max(...xs) - Math.min(...xs) + 2 * pad, Math.max(...ys) - Math.min(...ys) + 2 * pad], vein: k ? ray(a) : null});
    }
    return out;
  }
  const room = n => Math.min(Math.max(Math.ceil(n / 4), 1), 4);
  // strip: {src, n}, pictures side by side; or nothing, for empty wings whose cells are filled later with fill()
  function draw(n, strip) {
    const per = room(n), all = cells(per), id = "w" + ++ids, defs = node("defs"), glass = node("g", {class: "cells"}), veins = node("g", {class: "veins"});
    LOBES.forEach((l, i) => defs.append(node("clipPath", {id: `${id}l${i}`}, node("path", {d: path(l.pts)}))));
    const spots = all.map((c, i) => {
      defs.append(node("clipPath", {id: `${id}c${i}`}, node("path", {d: path(c.wedge)})));
      const spot = node("g", {"clip-path": `url(#${id}c${i})`, class: "cell"});
      glass.append(node("g", {"clip-path": `url(#${id}l${LOBES.indexOf(c.lobe)})`}, spot));
      if (c.vein) veins.append(node("g", {"clip-path": `url(#${id}l${LOBES.indexOf(c.lobe)})`}, node("path", {d: `M0 0L${c.vein.join(" ")}`})));
      return spot;
    });
    const half = (i, ...kids) => node("g", {class: "wing" + (i ? " right" : "")}, ...kids);
    const side = right => half(right, ...[glass, veins].map(g => { const h = node("g", {class: g.getAttribute("class")}); for (const k of [...g.children]) { const l = k.getAttribute("clip-path").match(/l(\d)\)/)[1]; if ((l === "1" || l === "2") === right) h.append(k); } return h; }),
      node("g", {class: "margin"}, ...(right ? [TOP, LOW] : [mirror(TOP), mirror(LOW)]).map(p => node("path", {d: path(p)}))));
    const svg = node("svg", {viewBox: "-72 -80 144 138", class: "butterfly", "aria-hidden": "true"}, defs, side(false), side(true),
      node("path", {class: "body", d: "M0 -50V50"}), node("path", {class: "feelers", d: "M1.5 -53C3 -64 9 -71 19 -73.5M-1.5 -53C-3 -64 -9 -71 -19 -73.5"}));
    svg.fill = (i, href, k = 0, of = 1) => {
      const [x, y, w, h] = all[i].box;
      spots[i].replaceChildren(node("svg", {x, y, width: w, height: h, viewBox: `${k * 160} 0 160 90`, preserveAspectRatio: "xMidYMid slice"}, node("image", {href, width: 160 * of, height: 90, preserveAspectRatio: of > 1 ? "none" : "xMidYMid slice"})));
      spots[i].classList.add("in");
    };
    svg.cells = all.length;
    if (strip) for (let i = 0; i < all.length; i++) svg.fill(i, strip.src, Math.floor(i * strip.n / all.length), strip.n);
    return svg;
  }
  return {draw};
})();
