"""CI check for the GitHub Pages site (site/). Standard library only.

    python3 scripts/check_site.py

- the expected files exist, including the vendored libraries' licence files;
- data/areas.json and every GeoJSON file parse; each GeoJSON is a FeatureCollection of Polygons with area_m2 and
  mean_confidence, and its feature count matches areas.json;
- every local href/src in the HTML files, url() in the CSS and file in areas.json resolves;
- links to this repository's files on GitHub (blob/tree URLs) resolve to files in the checkout; every other link
  is https;
- only page file types are present, and the whole site is under 5 MB.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
REPO = "https://github.com/Saikirangoudvennachad/building-change-detection"
PAGES_PREFIX = "/building-change-detection/"
REQUIRED = ["index.html", "404.html", "style.css", "app.js", "favicon.svg", "data/areas.json",
            "vendor/leaflet-1.9.4/leaflet.js", "vendor/leaflet-1.9.4/leaflet.css", "vendor/leaflet-1.9.4/LICENSE",
            "vendor/atkinson-hyperlegible-5.3.1/LICENSE", "vendor/ibm-plex-mono-5.3.2/LICENSE"]
ALLOWED = {".html", ".css", ".js", ".json", ".geojson", ".webp", ".svg", ".woff2", ""}
MAX_BYTES = 5 * 1024 * 1024


def fail(msg: str) -> None:
    print("FAIL:", msg)
    sys.exit(1)


def check_link(src: Path, url: str) -> None:
    if url.startswith(("#", "data:", "mailto:")):
        return
    u = urlparse(url)
    if u.scheme in ("http", "https"):
        if u.scheme != "https":
            fail(f"{src.name}: non-https link {url}")
        if url.startswith((REPO + "/blob/main/", REPO + "/tree/main/")):
            rel = url.split("/main/", 1)[1].split("#")[0]
            if not (ROOT / rel).exists():
                fail(f"{src.name}: {url} points to a missing repo file {rel}")
        return
    path = u.path
    if path.startswith(PAGES_PREFIX):  # absolute path on the Pages site (404.html)
        target = SITE / path[len(PAGES_PREFIX):]
    else:
        target = (src.parent / path).resolve()
    if path.endswith("/") or path == "":
        target = target / "index.html" if target.is_dir() or path.endswith("/") else target
    if not target.exists():
        fail(f"{src.name}: {url} does not resolve ({target})")


def main() -> None:
    for rel in REQUIRED:
        if not (SITE / rel).is_file():
            fail(f"missing site/{rel}")
    total = 0
    for f in SITE.rglob("*"):
        if f.is_file():
            if f.suffix not in ALLOWED:
                fail(f"unexpected file type {f.relative_to(ROOT)}")
            total += f.stat().st_size
    if total > MAX_BYTES:
        fail(f"site is {total:,} bytes, over {MAX_BYTES:,}")
    n_links = 0
    for html in SITE.glob("*.html"):
        for url in re.findall(r'(?:href|src)="([^"]+)"', html.read_text()):
            check_link(html, url)
            n_links += 1
    for css in SITE.glob("*.css"):
        for url in re.findall(r'url\("?([^")]+)"?\)', css.read_text()):
            check_link(css, url)
            n_links += 1
    meta = json.loads((SITE / "data/areas.json").read_text())
    n_geo = 0
    for a in meta["areas"]:
        for side in ("before", "after"):
            check_link(SITE / "index.html", a["images"][side])
        for m in a["models"].values():
            gj = json.loads((SITE / m["file"]).read_text())
            if gj.get("type") != "FeatureCollection":
                fail(f"{m['file']}: not a FeatureCollection")
            for f in gj["features"]:
                if f["geometry"]["type"] != "Polygon" or not {"area_m2", "mean_confidence"} <= f["properties"].keys():
                    fail(f"{m['file']}: bad feature")
            if len(gj["features"]) != m["polygons"]:
                fail(f"{m['file']}: {len(gj['features'])} features, areas.json says {m['polygons']}")
            n_geo += 1
    print(f"site OK: {total:,} bytes in all, {n_links} links in HTML/CSS checked, {n_geo} GeoJSON files parsed")


if __name__ == "__main__":
    main()
