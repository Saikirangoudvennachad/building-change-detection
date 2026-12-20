# Phase 4: building outlines, web service, Docker, local Kubernetes

[README](../README.md) · [Phase 1](phase1.md) · [Phase 2](phase2.md) · [Phase 3](phase3.md) · [Phase 4](phase4.md) · [GeoTIFF input](geotiff.md) · [NAIP demo](demo/README.md) · [Data and license](data-and-license.md)

## Results (Phase 4): building outlines, web service, Docker, local Kubernetes

The predicted change mask is turned into one polygon per changed building and served over HTTP from a
torch-free Docker image, deployed on a local Kubernetes cluster (kind). The model is the **U-Net INT8 static**
export (chosen on val F1 and file size: highest val F1 of the six Phase 3 variants, 0.8721, and the smallest file,
2.08 MB). Every number below comes from a real run; the commands are under [Reproduce](#reproduce). No model file is in the
repository or in the image; the model is mounted at run time.

### Building outlines (mask → GeoJSON)

`src/bcd/polygons.py`, written for this repo; the approach follows the author's earlier
[aerial-polygon-cleanup](https://github.com/Saikirangoudvennachad/aerial-polygon-cleanup) project
(morphology → hierarchy-aware tracing → topology-preserving simplification → validation):

1. **Clean the mask**: optional closing with an elliptical kernel (`close_px`), drop 4-connected components
   smaller than `min_area_px`, fill holes smaller than `max_hole_px` (background regions touching the image edge
   are never holes).
2. **Trace**: each 4-connected component becomes the exact union of its pixel squares, so outlines follow pixel
   edges and keep their holes. Rasterising the traced polygons gives back exactly the cleaned mask (tested on
   random masks with holes, pinches and diagonal contacts).
3. **Simplify**: Douglas-Peucker with `preserve_topology=True`, tolerance `simplify_px` in pixels.
4. **Validate and repair**: `shapely.is_valid`, then `make_valid` for any invalid polygon; polygonal parts below
   `min_area_px` are dropped.

**Coordinates.** LEVIR-CD PNGs carry no georeferencing, so GeoJSON coordinates are **pixels** by default:
x = column, y = row (y points down), origin at the top-left corner of the image, a pixel (r, c) covering
[c, c+1] × [r, r+1]. The output says so (`"coordinate_system": "pixel"`); this is not RFC 7946 longitude/latitude.
An optional affine transform `a,b,c,d,e,f` (GDAL/rasterio order: x' = a·x + b·y + c, y' = d·x + e·y + f) maps
pixels to a projected CRS when the real georeferencing is known. Rings are wound counter-clockwise (exterior) in
the output coordinates. **Areas** in m² use LEVIR-CD's ground sampling distance of **0.5 m per pixel**
(0.25 m² per pixel), as documented by the dataset authors (Chen & Shi, *Remote Sensing* 12(10):1662, 2020, and the
[LEVIR-CD page](https://justchenhao.github.io/LEVIR/)).

**Building-level matching.** Ground-truth buildings are the 4-connected components of the LEVIR-CD label mask, so
buildings that touch in a label count as one. A predicted building is one output polygon, rasterised (pixel
centres inside). A prediction matches a ground-truth building at pixel IoU ≥ 0.5, one-to-one (greedy by IoU).
The raw-mask baseline uses the 4-connected components of the thresholded mask as its buildings.

**Tuning on val only** (`scripts/polygon_eval.py tune`, 64 val pairs, U-Net INT8 static at its threshold 0.42):
grid `close_px` {0, 3, 5, 7} × `min_area_px` {0, 16, 32, 64, 128, 192, 256, 384} × `max_hole_px` {0, 32, 128} ×
`simplify_px` {0.5, 1, 1.5, 2, 2.5, 3}. Rule: the fewest median vertices per building among settings whose val
building F1 is within 0.005 of the best setting's (0.8125) and whose val pixel F1 is within 0.005 of the raw
mask's (0.8721). Selected: **close 0, min_area 256 px (64 m²), max_hole 32 px, simplify 1.5 px**. Two earlier
rules were tried on val and replaced before test was scored; both are recorded in `params.json`:
(1) "highest building F1 rounded to 3 decimals, then fewer vertices" picked simplify 0.5 px with a median of
74 vertices, i.e. hardly any simplification, decided by where the rounding fell; (2) "fewest vertices within
0.005 of the best building F1" picked simplify 2.0 px at the edge of the grid and cost 0.0061 val pixel F1,
because pixel fidelity was not constrained. The grid was then widened (min area up to 384, simplify up to 3) so
the selection is not at an edge. Closing never helped: it merges neighbouring buildings.

**Test, scored once** with the selected setting (128 pairs):

| | Pixel F1 | Pixel IoU | Building precision | Building recall | Building F1 | Median vertices / building | Invalid geometries |
|---|---|---|---|---|---|---|---|
| Raw mask (val) | 0.8721 | 0.7731 | 0.6986 | 0.7565 | 0.7264 | — | — |
| Polygons (val) | 0.8684 | 0.7674 | 0.8965 | 0.7418 | 0.8119 | 96 → 11 | 0 / 0 |
| Raw mask (test) | 0.8662 | 0.7639 | 0.6692 | 0.7231 | 0.6951 | — | — |
| **Polygons (test)** | **0.8618** | **0.7572** | **0.8616** | **0.7063** | **0.7763** | **94 → 11** | **0 / 0** |

- Pixel metrics are for the rasterised polygons vs the ground truth. Cleanup **costs 0.0044 pixel F1** on test
  (mostly the removed small regions and simplified edges) and **gains 0.081 building F1**: precision rises from
  0.669 to 0.862 because small fragments are no longer counted as buildings; recall drops from 0.723 to 0.706
  because real buildings under 256 px (64 m²) are dropped too.
- Test counts: 5,056 matched buildings, 812 unmatched predictions, 2,102 missed ground-truth buildings
  (raw mask: 5,176 / 2,559 / 1,982).
- Vertices: median per building before simplification (pixel-edge outline, collinear points removed) → after.
- Invalid geometries: share of polygons invalid before repair / after repair: **0% / 0%** on val (2,371 polygons)
  and test (5,878). Traced outlines are valid by construction and topology-preserving simplification kept them
  valid, so the repair step never triggered on LEVIR-CD; it is covered by unit tests with larger tolerances.

### Web service

`src/bcd/service.py`: FastAPI + onnxruntime CPU (no torch). One process loads the model at start-up and runs a
warm-up inference before reporting ready.

Settings (environment variables, from the ConfigMap in Kubernetes): `BCD_MODEL` (default `/models/model.onnx`),
`BCD_THRESHOLD_JSON` (default: `threshold.json` next to the model; the threshold is never hard-coded),
`BCD_THREADS` (onnxruntime threads), `BCD_MAX_CONCURRENT` (inferences at once per process, default 1; others
queue), `BCD_MAX_SIDE` (default 2048 px), `BCD_MAX_BYTES` (default 20 MiB per image), `BCD_LOG_DIR`, and the
cleanup settings `BCD_CLOSE_PX`, `BCD_MIN_AREA_PX`, `BCD_MAX_HOLE_PX`, `BCD_SIMPLIFY_PX` (defaults: the val
selection above), `BCD_PIXEL_SIZE_M` (0.5).

| Endpoint | |
|---|---|
| `GET /healthz` | 200 `{"status": "ok"}` while the process is up (liveness) |
| `GET /readyz` | 200 `{"ready": true, "model_version": ...}` once the model is loaded and a warm-up inference passed; 503 otherwise (readiness) |
| `POST /predict` | multipart form: `before`, `after` (PNG or JPEG files, or GeoTIFFs: see [GeoTIFF input](geotiff.md#service)); optional `include_mask=true` (adds the raw thresholded mask as a base64 PNG) and `transform=a,b,c,d,e,f` |
| `GET /metrics` | Prometheus text: `bcd_requests_total{endpoint,status}`, `bcd_errors_total{reason}`, `bcd_predict_latency_seconds` histogram |

Validation errors return JSON `{"error": <reason>, "detail": <message>}`, each covered by a test:

| Status | `error` | When |
|---|---|---|
| 415 | `unsupported_type` | a file is not a PNG, JPEG or GeoTIFF (checked by its magic bytes) |
| 400 | `undecodable` | truncated or corrupt image |
| 413 | `too_many_bytes` | a file is larger than `BCD_MAX_BYTES` |
| 413 | `too_large` | a side is larger than `BCD_MAX_SIDE` (read from the header, before decoding pixels) |
| 422 | `size_mismatch` | before and after differ in size |
| 422 | `size_not_multiple` | a side is not a multiple of 256 |
| 422 | `bad_transform` | `transform` is not six numbers |
| 422 | (FastAPI) | a required file is missing |
| 503 | `not_ready` | the model is not loaded |

GeoTIFF pairs have further checks (CRS, grid, bands, data type), listed in [GeoTIFF input](geotiff.md#service).

Example (test pair 7 through the Kubernetes Service; 121 buildings, only the first shown):

```bash
curl -s -F before=@data/LEVIR-CD/test/A/test_7.png -F after=@data/LEVIR-CD/test/B/test_7.png \
  http://127.0.0.1:30080/predict
```

```json
{
  "request_id": "7fa2a72b82174581a377f578ce79b9fc",
  "model": {
    "version": "siamese_unet-int8_static-2fae116f7ef2",
    "file": "model.onnx",
    "sha256": "2fae116f7ef2b5f7fd619b11ac511aa120c2ec84cd902c102de9da76c4ff2129",
    "precision": "int8_static",
    "threshold": 0.42,
    "threshold_source": "/models/threshold.json",
    "cleanup": {"close_px": 0, "min_area_px": 256, "max_hole_px": 32, "simplify_px": 1.5},
    "service_version": "0.1.0"
  },
  "image": {"width": 1024, "height": 1024},
  "summary": {
    "buildings": 121,
    "changed_pixels": 120601,
    "changed_area_m2": 30150.25,
    "mean_probability_in_polygons": 0.951,
    "near_threshold_share": 0.004814,
    "invalid_geometries_repaired": 0,
    "latency_ms": 509.2
  },
  "geojson": {
    "type": "FeatureCollection",
    "coordinate_system": "pixel",
    "features": [
      {
        "type": "Feature",
        "id": 0,
        "geometry": {"type": "Polygon", "coordinates": [[[590.0, 56.0], [598.0, 58.0], [609.0, 57.0],
          [615.0, 54.0], [618.0, 58.0], [620.0, 85.0], [613.0, 89.0], [597.0, 91.0], [591.0, 89.0], [590.0, 56.0]]]},
        "properties": {"id": 0, "area_px": 929.0, "vertices": 9, "area_m2": 232.25}
      }
    ]
  }
}
```

`latency_ms` is measured in the service (decode, queue, inference, polygons), not including the upload.
This response was recorded in Phase 4. Since GeoTIFF support was added, `image` also carries `"format": "image"`
(or `"geotiff"`), and each confidence-log line has a `format` field.

### Confidence logging and drift

For every successful `/predict`, the service appends one JSON line to `$BCD_LOG_DIR/predictions-YYYYMMDD.jsonl`
(`logs/` locally and `logs/k8s/<pod>/` from the cluster, both gitignored): `ts`, `request_id`, `model_version`,
`threshold`, `width`, `height`, `latency_ms`, `buildings`, `mean_prob_in_polygons` (mean predicted probability
over the pixels inside the output polygons) and `near_threshold_share` (share of all pixels with
|p − threshold| ≤ 0.1). Image bytes, file names and coordinates are never logged; rejected requests are counted
in `/metrics`, not logged.

How this would flag drift (no labels are needed): compute the same fields on the val split as a reference, then
compare a rolling window of production lines with it. A falling `mean_prob_in_polygons` (the model is less sure of
the buildings it outputs) or a rising `near_threshold_share` (more pixels in the uncertain band) suggests inputs
unlike LEVIR-CD (new sensor, season, resolution or region), and a shift in `buildings` per image or in image sizes
shows a change in what is being sent. Each line carries `model_version`, so a change after a model update can be
told apart from a change in the inputs. Alerts would compare window statistics (for example a population
stability index, or the median against the val reference ± a margin) rather than single requests. This is the
design; no drift monitor is implemented in this repo.

### Docker

`Dockerfile`: two stages on `python:3.12-slim` (pinned by digest). The build stage installs only the locked
`serve` dependency group (hash-checked: onnxruntime CPU, numpy, Pillow, OpenCV headless, Shapely, FastAPI,
uvicorn) plus this package; **no torch**. The runtime stage runs as a non-root user (uid 10001), has a
`HEALTHCHECK` on `/healthz` and sets `MALLOC_ARENA_MAX=2`. **The image contains no model**: mount one at run time.
The image is never pushed to a registry.

- Size (linux/arm64, Colima): **552 MB** unpacked on disk, **138 MB** compressed content; the Python environment
  layer is 254 MB, the rest is `python:3.12-slim`.
- Since GeoTIFF support was added (rasterio, which bundles GDAL, plus the system `libexpat1` it links), the image
  built in CI (linux/amd64) grew from 658 MB to **823 MB** on disk, and from 167 MB to **207 MB** of content
  (`docker image ls` in CI runs 50539452454 and 50567213465). The arm64 numbers above were not re-measured.
- **Parity**: the containerised service's masks on all 128 test pairs equal the C++ program's masks (which equal
  the Python onnxruntime masks): **0 of 134,217,728 pixels differ**, both for `docker run` and through the
  Kubernetes Service.
- CI builds the image, starts it with a random-weight model mounted read-only, and checks `/readyz`, `/predict`,
  a 422, `/metrics`, the non-root user and that torch is absent.

```bash
docker build -t bcd-service .
docker run -p 8000:8000 -v "$PWD/exports/siamese_unet/int8_static:/models:ro" bcd-service
curl localhost:8000/readyz
```

With Colima, mount folders under your home directory (Colima shares `$HOME` with its VM by default).

### Kubernetes (kind, local only)

Plain YAML in `k8s/` rather than kustomize: there is one environment and nothing to overlay; the one
machine-specific value, the host folder with the model, lives in the generated kind config.

- `Deployment`: 2 replicas; requests 500m CPU / 768 Mi, limits 2 CPU / 1.5 Gi; readiness probe `/readyz`,
  liveness probe `/healthz`; rolling update with `maxSurge 1`, `maxUnavailable 0`; a `preStop` sleep of 8 s so
  the pod leaves the Service before uvicorn drains; non-root, read-only root filesystem, no capabilities.
- `ConfigMap`: the service settings (`BCD_THREADS=2` = the CPU limit, `BCD_MAX_CONCURRENT=1`, cleanup settings).
- Model: host folder → kind node (`extraMounts`, read-only) → pod (`hostPath`). Confidence logs go to
  `logs/k8s/<pod>/` the same way.
- `Service`: NodePort 30080, mapped to `127.0.0.1:30080` on the host by kind.
- `HorizontalPodAutoscaler`: 2–3 replicas at 70% CPU (of the request), with metrics-server v0.9.2 (pinned by
  sha256; one extra flag, `--kubelet-insecure-tls`, for kind's self-signed kubelet certificate). Under
  concurrency-8 load it scaled 2 → 3 replicas. The node has only 4 CPUs, so a third replica adds no capacity;
  **the HPA is removed for the measurements below**, which run at a fixed 2 replicas.

The cluster runs in its own Colima profile, `bcd` (**4 CPUs, 8 GiB**), separate from the default Colima VM. The
scripts never change the global Docker context or `~/.kube/config`: Docker commands use
`DOCKER_CONTEXT=colima-bcd` and kind/kubectl use `tools/kubeconfig`.

```bash
colima start --profile bcd --cpu 4 --memory 8 --disk 30 --activate=false   # --activate=false: keep the global context
scripts/get_tools.sh       # kind v0.33.0 + kubectl v1.37.4 into tools/bin (sha256-checked, gitignored)
scripts/k8s_up.sh          # kind cluster, image build + kind load, metrics-server, k8s/ manifests
source scripts/k8s_env.sh  # PATH, DOCKER_CONTEXT and KUBECONFIG for this shell only
kubectl -n bcd get pods
curl 127.0.0.1:30080/readyz
```

### Rolling update and load test

Environment for both: Mac on AC power (`pmset -g batt` at the start and end), Apple M4 host; Colima profile `bcd`
with **4 vCPUs and 8 GiB — the limit for everything below**; kind node with 4 CPUs; 2 replicas, each 2 CPU limit,
2 onnxruntime threads, 1 inference at a time, 1 uvicorn worker. Client: `scripts/load_test.py` on the host, POST
`/predict` with 1024×1024 LEVIR-CD test pairs (first 32, cycled), a new connection per request (kube-proxy
balances connections, not requests: in a first run with keep-alive, all four connections at concurrency 4 landed
on one pod and the other stayed idle). Latency is client-side and includes uploading the two PNGs (1.1–2.6 MB each, 1.8 MB on average).

**Rolling update without dropped requests**: 3 × `kubectl rollout restart` in a row under concurrency-4 load:
**143 requests, 0 failed**; the rollouts took 9.3, 10.8 and 8.1 s.

**Load** (60 s per level after 3 warm-up requests per worker):

| Concurrency | Requests | Failed | Throughput (pairs/s) | p50 (ms) | p90 (ms) | p99 (ms) |
|---|---|---|---|---|---|---|
| 1 | 90 | 0 | 1.49 | 659 | 767 | 866 |
| 4 | 134 | 0 | 2.17 | 1,841 | 2,706 | 3,243 |
| 8 | 150 | 0 | 2.39 | 3,432 | 5,292 | 6,104 |

What limits it:
- **CPU.** From concurrency 4, the `bcd` VM used 3.7–3.8 of its 4 vCPUs (median of 5 s samples: 368% and 381%
  of one core) and `kubectl top` showed both pods at 1.0–1.8 CPU (mostly 1.4–1.8) of their 2-CPU limits. Two pods × 2 CPUs is the whole
  VM, so throughput levels off near 2.4 pairs/s and further requests only queue (p50 grows with concurrency).
- **Threads.** Each pod runs one inference at a time with 2 onnxruntime threads, equal to its CPU limit. An
  earlier configuration that let each pod run several requests at once on uvicorn's thread pool used
  1.3–1.5 GiB per pod (close to its limit); the bounded version uses about 0.5 GiB at similar throughput
  (2.35 vs 2.39 pairs/s at concurrency 8; that earlier run also used keep-alive connections).
- **Single request.** At concurrency 1 a pair takes 659 ms end to end, against 275 ms for the bare INT8 forward
  pass with 4 threads on the host in Phase 3: here it runs with 2 threads inside a VM and also includes the
  upload, PNG decoding, polygon tracing and the JSON response.
- **Background.** The shared default Colima VM (other projects' containers) used a median of 0.4–0.9 cores and
  other host processes 1.2–1.4 cores (another project's browser tests were running) during the levels; the
  10-core host was not saturated, but these numbers were not measured on an idle machine.

## Reproduce

Phase 4 (polygons, service, Docker, Kubernetes), with the U-Net INT8 static export from Phase 3:

```bash
# polygon cleanup: tune on val (writes exports/polygons/val_grid.json, params.json), then test once (test.json)
caffeinate -i uv run python scripts/polygon_eval.py tune --model exports/siamese_unet/int8_static/model.onnx
caffeinate -i uv run python scripts/polygon_eval.py test --model exports/siamese_unet/int8_static/model.onnx

# service locally
BCD_MODEL=exports/siamese_unet/int8_static/model.onnx uv run uvicorn --factory bcd.service:create_app --port 8000

# Docker image, container parity on the 128 test pairs, CI's smoke test
docker build -t bcd-service .
docker run -d --name bcd -p 8000:8000 -v "$PWD/exports/siamese_unet/int8_static:/models:ro" bcd-service
uv run python scripts/service_parity.py --url http://localhost:8000 --reference exports/siamese_unet/int8_static
docker image ls bcd-service
uv run python scripts/container_smoke.py --image bcd-service

# kind on its own Colima profile (see [Kubernetes](#kubernetes-kind-local-only)), then parity, rolling update and load (on AC power)
colima start --profile bcd --cpu 4 --memory 8 --disk 30 --activate=false
scripts/get_tools.sh && scripts/k8s_up.sh && source scripts/k8s_env.sh
uv run python scripts/service_parity.py --url http://127.0.0.1:30080 --reference exports/siamese_unet/int8_static
kubectl -n bcd delete hpa bcd-service        # measure at a fixed 2 replicas
caffeinate -i uv run python scripts/load_test.py rollout --concurrency 4 --repeats 3 --out exports/k8s/rollout.json
caffeinate -i uv run python scripts/load_test.py load --concurrency 1 4 8 --duration 60 --out exports/k8s/load.json
```

`caffeinate -i` (macOS) only keeps the machine awake during the run; drop it elsewhere.
