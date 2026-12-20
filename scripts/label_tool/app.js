// NAIP label tool. Points are kept in the area's pixel grid (col, row), autosaved to localStorage on every
// change, and written to docs/naip-labels/raw/<box>.geojson by the local server on Save. No model output here.
"use strict";

const STORE = "bcd-naip-labels-v1";
const HIT_PX = 9;        // screen pixels: clicking this close to a point removes it
const SCALE_M = 25;      // scale bar length in metres

const el = (id) => document.getElementById(id);
const state = { boxes: [], i: 0, showAfter: true, side: false, zoom: 2, images: {}, undo: {} };
let store = JSON.parse(localStorage.getItem(STORE) || "{}");

function persist() { localStorage.setItem(STORE, JSON.stringify(store)); }
function box() { return state.boxes[state.i]; }
function entry(id = box().id) { return (store[id] ||= { points: [], dirty: false }); }

function loadImage(src) {
  return new Promise((ok, fail) => { const im = new Image(); im.onload = () => ok(im); im.onerror = fail; im.src = src; });
}

async function images(b) {
  if (!state.images[b.id]) {
    const [before, after] = await Promise.all([loadImage(`boxes/${b.id}_before.png`), loadImage(`boxes/${b.id}_after.png`)]);
    state.images[b.id] = { before, after };
  }
  return state.images[b.id];
}

async function restoreFromServer(b) {
  if (store[b.id]) return;
  const r = await fetch(`saved/${b.id}`);
  if (!r.ok) return;
  const gj = await r.json();
  store[b.id] = { points: gj.features.map((f) => ({ col: f.properties.col, row: f.properties.row, sure: f.properties.sure })), dirty: false };
  persist();
}

function draw() {
  const b = box(), im = state.images[b.id], z = state.zoom;
  const [ox, oy] = b.crop_origin_px, [bx, by, bw, bh] = b.box_px_in_crop;
  const views = state.side ? [["viewA", false], ["viewB", true]] : [["viewA", state.showAfter]];
  el("viewB").hidden = !state.side;
  for (const [vid, after] of views) {
    const fig = el(vid), cv = fig.querySelector("canvas"), ctx = cv.getContext("2d");
    const img = after ? im.after : im.before;
    cv.width = img.width * z; cv.height = img.height * z;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(img, 0, 0, cv.width, cv.height);
    // dim the context margin outside the box
    ctx.fillStyle = "rgba(0,0,0,0.45)";
    ctx.beginPath(); ctx.rect(0, 0, cv.width, cv.height); ctx.rect(bx * z, by * z, bw * z, bh * z); ctx.fill("evenodd");
    ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1; ctx.strokeRect(bx * z + 0.5, by * z + 0.5, bw * z - 1, bh * z - 1);
    for (const p of entry().points) {
      const x = (p.col - ox) * z, y = (p.row - oy) * z, r = 4 + 1.5 * z;
      ctx.lineWidth = 2;
      if (p.sure) {
        ctx.fillStyle = "#ffd700"; ctx.strokeStyle = "#000";
        ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
      } else {
        ctx.strokeStyle = "#000"; ctx.lineWidth = 4;
        ctx.beginPath(); ctx.arc(x, y, r + 1, 0, 2 * Math.PI); ctx.stroke();
        ctx.strokeStyle = "#00e5ff"; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(x, y, r + 1, 0, 2 * Math.PI); ctx.stroke();
      }
    }
    const year = after ? b.years[1] : b.years[0];
    fig.querySelector("figcaption").textContent = `${year} (${after ? "later" : "earlier"}) · ${b.id}`;
  }
  el("which").textContent = state.showAfter ? `${b.years[1]} (later)` : `${b.years[0]} (earlier)`;
  el("flip").setAttribute("aria-pressed", String(!state.showAfter));
  el("flip").disabled = state.side;
  el("side").setAttribute("aria-pressed", String(state.side));
  el("scalebar").style.width = `${(SCALE_M / b.pixel_size_m) * z}px`;
  el("scaletext").textContent = `${SCALE_M} m`;
  const pts = entry().points, sure = pts.filter((p) => p.sure).length;
  el("counts").textContent = `${sure} sure, ${pts.length - sure} unsure in this box. All boxes: ` +
    state.boxes.map((x) => `${x.id} ${(store[x.id]?.points || []).length}${store[x.id]?.dirty ? "*" : ""}`).join(" · ") +
    "  (* = unsaved)";
  const st = el("status");
  st.textContent = entry().dirty ? "Unsaved changes (autosaved in this browser)" : "Saved";
  st.className = entry().dirty ? "dirty" : "";
}

function change(action) {
  const e = entry();
  (state.undo[box().id] ||= []).push(action);
  if (action.type === "add") e.points.push(action.point); else e.points.splice(action.index, 1);
  e.dirty = true; persist(); draw();
}

function onClick(ev) {
  const b = box(), z = state.zoom, cv = ev.currentTarget, rect = cv.getBoundingClientRect();
  const sx = (ev.clientX - rect.left) * (cv.width / rect.width), sy = (ev.clientY - rect.top) * (cv.height / rect.height);
  const [ox, oy] = b.crop_origin_px, [bx, by, bw, bh] = b.box_px_in_crop;
  const pts = entry().points;
  let best = -1, bestD = HIT_PX;
  pts.forEach((p, k) => { const d = Math.hypot((p.col - ox) * z - sx, (p.row - oy) * z - sy); if (d <= bestD) { best = k; bestD = d; } });
  if (best >= 0) return change({ type: "remove", index: best, point: pts[best] });
  const cx = sx / z, cy = sy / z;
  if (cx < bx || cy < by || cx > bx + bw || cy > by + bh) { el("status").textContent = "Outside the box: not added"; return; }
  change({ type: "add", point: { col: +(cx + ox).toFixed(2), row: +(cy + oy).toFixed(2), sure: !ev.shiftKey } });
}

function undo() {
  const a = (state.undo[box().id] || []).pop();
  if (!a) return;
  const e = entry();
  if (a.type === "add") e.points.splice(e.points.lastIndexOf(a.point), 1); else e.points.splice(a.index, 0, a.point);
  e.dirty = true; persist(); draw();
}

async function save() {
  const b = box(), e = entry();
  el("status").textContent = "Saving…";
  try {
    const r = await fetch(`save/${b.id}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ points: e.points }) });
    const res = await r.json();
    if (!r.ok) throw new Error(res.error);
    e.dirty = false; persist(); draw();
    el("status").textContent = `Saved ${res.saved}: ${res.sure} sure, ${res.unsure} unsure`;
  } catch (err) {
    el("status").textContent = `Save failed (${err.message}); your points are still autosaved in this browser`;
    el("status").className = "dirty";
  }
}

async function go(i) {
  state.i = (i + state.boxes.length) % state.boxes.length;
  el("box").value = box().id;
  await restoreFromServer(box());
  await images(box());
  draw();
}

async function init() {
  state.boxes = await (await fetch("boxes/boxes.json")).json();
  for (const b of state.boxes) el("box").add(new Option(b.id, b.id));
  for (const id of ["viewA", "viewB"]) el(id).querySelector("canvas").addEventListener("click", onClick);
  el("box").addEventListener("change", () => go(state.boxes.findIndex((b) => b.id === el("box").value)));
  el("prev").addEventListener("click", () => go(state.i - 1));
  el("next").addEventListener("click", () => go(state.i + 1));
  el("flip").addEventListener("click", () => { state.showAfter = !state.showAfter; draw(); });
  el("side").addEventListener("click", () => {
    state.side = !state.side;
    if (state.side) {  // pick the largest zoom at which both images fit side by side
      const w = box().crop_size_px[0], avail = el("views").clientWidth - 12;
      state.zoom = Math.max(1, Math.min(4, Math.floor(avail / (2 * w))));
      el("zoom").value = String(state.zoom);
    }
    draw();
  });
  el("zoom").addEventListener("change", () => { state.zoom = +el("zoom").value; draw(); });
  el("undo").addEventListener("click", undo);
  el("save").addEventListener("click", save);
  document.addEventListener("keydown", (ev) => {
    if (ev.target.tagName === "SELECT") return;
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "s") { ev.preventDefault(); save(); return; }
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") { ev.preventDefault(); undo(); return; }
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    if (ev.code === "Space") { ev.preventDefault(); if (!state.side) { state.showAfter = !state.showAfter; draw(); } }
    else if (ev.key === "z" || ev.key === "u") undo();
    else if (ev.key === "n") go(state.i + 1);
    else if (ev.key === "p") go(state.i - 1);
  });
  window.addEventListener("beforeunload", (ev) => { if (state.boxes.some((b) => store[b.id]?.dirty)) ev.preventDefault(); });
  await go(0);
}

init();
