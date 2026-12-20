// Map page: NAIP before/after swipe and three models' outlines. Data from scripts/build_site.py data.
"use strict";

const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
// Okabe-Ito colours (distinguishable with the common colour-vision deficiencies), plus a different dash per model
// so the outlines are told apart without colour too.
const STYLE = {
  unet: { color: "#E69F00", dashArray: "7 5", name: "orange, dashed" },
  unet_robust: { color: "#56B4E9", dashArray: null, name: "sky blue, solid" },
  segformer: { color: "#CC79A7", dashArray: "2 4", name: "pink, dotted" },
};
const ORDER = ["unet", "unet_robust", "segformer"];
const $ = (s) => document.querySelector(s);
const fmt = (v, d = 0) => (v === null || v === undefined ? "n/a" : Number(v).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d }));
const pct = (v) => (v === null || v === undefined ? "n/a" : `${(100 * v).toFixed(1)}%`);

const map = L.map("map", {
  zoomSnap: 0.25, zoomAnimation: !reduced, fadeAnimation: !reduced, markerZoomAnimation: !reduced,
  inertia: !reduced, attributionControl: true, maxBoundsViscosity: 1.0, keyboard: true,
});
map.attributionControl.setPrefix('<a href="https://leafletjs.com">Leaflet</a>');
map.createPane("before").style.zIndex = 200;
map.createPane("after").style.zIndex = 210;
map.createPane("outlines").style.zIndex = 400;  // clipped with the later photo: outlines come from it
const renderer = L.canvas({ padding: 0.5, tolerance: 5, pane: "outlines" });

const divider = L.DomUtil.create("div", "divider", map.getContainer());
const dl = L.DomUtil.create("span", "l", divider), dr = L.DomUtil.create("span", "r", divider);

let meta, area, layers = {}, images = [];
const shown = { unet: true, unet_robust: true, segformer: false };  // SegFormer off at first: three sets of outlines hide the earlier photo
const cache = {};

function clip() {
  const size = map.getSize(), x = (size.x * $("#swipe").value) / 100;
  const nw = map.containerPointToLayerPoint([0, 0]), se = map.containerPointToLayerPoint(size);
  const cx = map.containerPointToLayerPoint([x, 0]).x;
  const rect = `rect(${nw.y}px, ${se.x}px, ${se.y}px, ${cx}px)`;
  map.getPane("after").style.clip = rect;
  map.getPane("outlines").style.clip = rect;
  divider.style.left = `${x}px`;
}

function swatch(key) {
  const s = STYLE[key];
  return `<svg width="36" height="12" aria-hidden="true"><line x1="2" y1="6" x2="34" y2="6" stroke="#0f1b24" stroke-width="5"/>` +
    `<line x1="2" y1="6" x2="34" y2="6" stroke="${s.color}" stroke-width="3" ${s.dashArray ? `stroke-dasharray="${s.dashArray}"` : ""}/></svg>`;
}

function popup(key, p) {
  return `<strong>${area.models[key].label}</strong>Area: <span class="num">${fmt(p.area_m2)}&nbsp;m²</span><br>` +
    `Mean confidence: <span class="num">${fmt(p.mean_confidence, 2)}</span>`;
}

async function geo(key) {
  const f = area.models[key].file;
  return (cache[f] ||= fetch(f).then((r) => r.json()));
}

async function drawModels() {
  for (const g of Object.values(layers)) g.remove();
  layers = {};
  for (const key of ORDER) {
    if (!shown[key]) continue;
    const s = STYLE[key], data = await geo(key);
    const halo = L.geoJSON(data, { renderer, interactive: false, style: { color: "#0f1b24", weight: 4.5, opacity: 0.7, fill: false, dashArray: s.dashArray } });
    const line = L.geoJSON(data, {
      renderer, style: { color: s.color, weight: 2.25, opacity: 1, fillOpacity: 0, dashArray: s.dashArray },
      onEachFeature: (f, l) => l.bindPopup(popup(key, f.properties)),
    });
    layers[key] = L.layerGroup([halo, line]).addTo(map);
  }
}

function ledger() {
  const [y0, y1] = area.years;
  $("#ledger-caption").textContent = `${area.title}: polygons per model`;
  $("#ledger-table tbody").innerHTML = ORDER.map((k) => {
    const m = area.models[k];
    return `<tr><th scope="row">${m.label}</th><td class="n">${fmt(m.polygons)}</td>` +
      `<td class="n">${m.median_area_m2 === null ? "n/a" : `${fmt(m.median_area_m2)}&nbsp;m²`}</td>` +
      `<td class="n">${fmt(m.median_confidence, 2)}</td><td class="n">${pct(m.share_not_touching_osm)}</td></tr>`;
  }).join("");
  $("#ledger-note").innerHTML = `NAIP ${y0} and ${y1}. Off OSM: the share of polygons touching no OpenStreetMap building. ` +
    `A typical house here covers about 200&nbsp;m², so a much larger median area ` +
    `means neighbouring houses were merged. OpenStreetMap snapshot: ${meta.osm_snapshot[area.id].slice(0, 10)}, footprints ` +
    `buffered by ${meta.osm_buffer_m} m.`;
  $("#year-left").textContent = y0; $("#year-right").textContent = y1;
  dl.textContent = String(y0); dr.textContent = String(y1);
  $("#swipe").setAttribute("aria-valuetext", `${$("#swipe").value}% of the map shows ${y0}, the rest ${y1}`);
  for (const k of ORDER) $(`#count-${k}`).textContent = `${fmt(area.models[k].polygons)} polygons`;
}

async function selectArea(id, fit = true) {
  area = meta.areas.find((a) => a.id === id);
  for (const b of document.querySelectorAll("#area-buttons button")) b.setAttribute("aria-pressed", String(b.dataset.id === id));
  for (const im of images) im.remove();
  const b = L.latLngBounds(area.bounds);
  images = [
    L.imageOverlay(area.images.before, b, { pane: "before", alt: `NAIP ${area.years[0]}, ${area.title}` }).addTo(map),
    L.imageOverlay(area.images.after, b, { pane: "after", alt: `NAIP ${area.years[1]}, ${area.title}` }).addTo(map),
  ];
  map.setMaxBounds(b.pad(0.25));
  if (fit) {
    map.fitBounds(b, { animate: false });
    map.setMinZoom(map.getZoom() - 1);
    map.setMaxZoom(20);
  }
  ledger();
  await drawModels();
  clip();
  const url = new URL(location.href);
  url.searchParams.set("area", id);
  history.replaceState(null, "", url);
}

async function init() {
  meta = await (await fetch("data/areas.json")).json();
  $("#area-buttons").innerHTML = meta.areas.map((a) => `<button type="button" data-id="${a.id}" aria-pressed="false">${a.title}</button>`).join("");
  for (const b of document.querySelectorAll("#area-buttons button")) b.addEventListener("click", () => selectArea(b.dataset.id));
  $("#model-toggles").innerHTML = ORDER.map((k) =>
    `<label class="toggle"><input type="checkbox" id="show-${k}"${shown[k] ? " checked" : ""}> ${swatch(k)}` +
    `<span>${meta.areas[0].models[k].label} <span class="count" id="count-${k}"></span>` +
    `<span class="visually-hidden">, outline ${STYLE[k].name}</span></span></label>`).join("");
  for (const k of ORDER) $(`#show-${k}`).addEventListener("change", (e) => { shown[k] = e.target.checked; drawModels(); });
  $("#swipe").addEventListener("input", () => { clip(); ledger(); });
  map.on("move zoom resize viewreset zoomend moveend", clip);
  const want = new URL(location.href).searchParams.get("area");
  await selectArea(meta.areas.some((a) => a.id === want) ? want : meta.areas[0].id);
}

init();
