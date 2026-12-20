"""HTTP service: two images (PNG/JPEG, or GeoTIFF) in, building-change polygons out. FastAPI + onnxruntime CPU, no torch.

    BCD_MODEL=exports/siamese_unet/int8_static/model.onnx uv run uvicorn --factory bcd.service:create_app --port 8000

Settings (environment variables):
  BCD_MODEL            path to model.onnx (default /models/model.onnx)
  BCD_THRESHOLD_JSON   threshold file (default: threshold.json next to the model); its top-level "threshold"
  BCD_THREADS          onnxruntime intra-op threads (default 0 = onnxruntime's choice)
  BCD_MAX_CONCURRENT   inferences run at the same time in this process (default 1; others wait in line)
  BCD_MAX_SIDE         largest accepted image side in pixels (default 2048)
  BCD_MAX_BYTES        largest accepted upload per image in bytes (default 20 MiB)
  BCD_LOG_DIR          folder for the confidence log, one JSON line per request (default logs)
  BCD_CLOSE_PX, BCD_MIN_AREA_PX, BCD_MAX_HOLE_PX, BCD_SIMPLIFY_PX   polygon cleanup (defaults: tuned on val)
  BCD_PIXEL_SIZE_M     ground size of a pixel, for areas (default 0.5, LEVIR-CD)
  BCD_MATCH_HISTOGRAM  default of the match_histogram form field (default false; see bcd.histmatch)

Endpoints: GET /healthz, GET /readyz, POST /predict, GET /metrics.

PNG/JPEG pairs: sides must be multiples of 256; polygons in pixel coordinates (or an optional affine).
GeoTIFF pairs (3-band uint8, same CRS, size and grid): any size (padded internally); polygons in EPSG:4326
with per-building area_m2 and mean_confidence (bcd.geo).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from PIL import Image
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest

from bcd import geo, histmatch
from bcd.infer import TILE, Predictor
from bcd.polygons import DEFAULT_CLEANUP, CleanupParams, mask_to_polygons, rasterize, to_geojson

log = logging.getLogger("bcd.service")

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"
TIFF_MAGIC = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")  # classic and BigTIFF, both byte orders
NEAR_THRESHOLD = 0.1  # confidence log: share of pixels with |p - threshold| <= this


def _env(name: str, default, cast=str):
    v = os.environ.get(name)
    return default if v in (None, "") else cast(v)


@dataclass
class Settings:
    model: Path = field(default_factory=lambda: Path(_env("BCD_MODEL", "/models/model.onnx")))
    threshold_json: Path | None = field(default_factory=lambda: _env("BCD_THRESHOLD_JSON", None, Path))
    threads: int = field(default_factory=lambda: _env("BCD_THREADS", 0, int))
    max_concurrent: int = field(default_factory=lambda: _env("BCD_MAX_CONCURRENT", 1, int))
    max_side: int = field(default_factory=lambda: _env("BCD_MAX_SIDE", 2048, int))
    max_bytes: int = field(default_factory=lambda: _env("BCD_MAX_BYTES", 20 * 2**20, int))
    log_dir: Path = field(default_factory=lambda: Path(_env("BCD_LOG_DIR", "logs")))
    pixel_size_m: float = field(default_factory=lambda: _env("BCD_PIXEL_SIZE_M", 0.5, float))
    match_histogram: bool = field(default_factory=lambda: _env("BCD_MATCH_HISTOGRAM", False,
                                                              lambda v: v.lower() in ("1", "true", "yes")))
    cleanup: CleanupParams = field(default_factory=lambda: CleanupParams(
        # defaults selected on val with the U-Net INT8 static model (scripts/polygon_eval.py tune)
        close_px=_env("BCD_CLOSE_PX", DEFAULT_CLEANUP.close_px, int),
        min_area_px=_env("BCD_MIN_AREA_PX", DEFAULT_CLEANUP.min_area_px, int),
        max_hole_px=_env("BCD_MAX_HOLE_PX", DEFAULT_CLEANUP.max_hole_px, int),
        simplify_px=_env("BCD_SIMPLIFY_PX", DEFAULT_CLEANUP.simplify_px, float),
    ))


class ConfidenceLog:
    """One JSON line per request in <dir>/predictions-YYYYMMDD.jsonl. Never contains image bytes."""

    def __init__(self, directory: Path):
        self.dir = directory
        self.lock = threading.Lock()

    def write(self, record: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / f"predictions-{datetime.now(UTC):%Y%m%d}.jsonl"
        line = json.dumps(record, separators=(",", ":"))
        with self.lock, path.open("a") as f:
            f.write(line + "\n")


class Metrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        self.requests = Counter("bcd_requests_total", "HTTP requests", ["endpoint", "status"], registry=self.registry)
        self.errors = Counter("bcd_errors_total", "Rejected or failed /predict requests", ["reason"],
                              registry=self.registry)
        self.latency = Histogram("bcd_predict_latency_seconds", "Successful /predict latency (seconds)",
                                 buckets=(0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10),
                                 registry=self.registry)


class ApiError(HTTPException):
    def __init__(self, status: int, reason: str, detail: str):
        super().__init__(status_code=status, detail=detail)
        self.reason = reason


def read_bytes(upload: UploadFile, name: str, s: Settings) -> tuple[bytes, str]:
    """Upload bytes (within the byte limit) and their format: "image" (PNG/JPEG) or "geotiff"."""
    data = upload.file.read(s.max_bytes + 1)
    if len(data) > s.max_bytes:
        raise ApiError(413, "too_many_bytes", f"{name}: larger than {s.max_bytes} bytes")
    if data.startswith((PNG_MAGIC, JPEG_MAGIC)):
        return data, "image"
    if data.startswith(TIFF_MAGIC):
        return data, "geotiff"
    raise ApiError(415, "unsupported_type", f"{name}: not a PNG, JPEG or GeoTIFF image")


def decode_image(data: bytes, name: str, s: Settings) -> np.ndarray:
    try:
        im = Image.open(io.BytesIO(data))
        w, h = im.size  # header only: check the size before decoding pixels
        if max(w, h) > s.max_side:
            raise ApiError(413, "too_large", f"{name}: {w}x{h} exceeds the maximum side of {s.max_side} px")
        return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except ApiError:
        raise
    except Exception as e:  # noqa: BLE001  (any decoder failure means a truncated or corrupt file)
        raise ApiError(400, "undecodable", f"{name}: cannot decode image ({type(e).__name__})") from None


def parse_transform(text: str | None) -> tuple[float, ...] | None:
    if not text:
        return None
    try:
        t = tuple(float(v) for v in text.split(","))
    except ValueError:
        t = ()
    if len(t) != 6:
        raise ApiError(422, "bad_transform", "transform: six comma-separated numbers a,b,c,d,e,f")
    return t


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or Settings()
    state = {"predictor": None, "ready": False, "error": None}
    metrics = Metrics()
    clog = ConfidenceLog(s.log_dir)
    # Bounded inference concurrency: onnxruntime already uses BCD_THREADS cores per run, so running more
    # requests at once only adds memory and CPU contention; extra requests wait here.
    slots = threading.BoundedSemaphore(max(1, s.max_concurrent))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            p = Predictor(s.model, s.threshold_json, threads=s.threads)
            z = np.zeros((TILE, TILE, 3), np.uint8)
            p.predict(z, z)  # warm-up inference
            state["predictor"], state["ready"] = p, True
            log.info("model %s loaded, threshold %s", p.version, p.threshold)
        except Exception as e:  # noqa: BLE001  (stay up, report not ready via /readyz)
            state["error"] = f"{type(e).__name__}: {e}"
            log.error("model not loaded: %s", state["error"])
        yield

    app = FastAPI(title="Building change detection", version=pkg_version("building-change-detection"),
                  lifespan=lifespan)

    @app.middleware("http")
    async def count(request: Request, call_next):
        response = await call_next(request)
        metrics.requests.labels(request.url.path, str(response.status_code)).inc()
        return response

    @app.exception_handler(ApiError)
    async def api_error(request: Request, e: ApiError):
        metrics.errors.labels(e.reason).inc()
        return JSONResponse({"error": e.reason, "detail": e.detail}, status_code=e.status_code)

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz():
        if not state["ready"]:
            return JSONResponse({"ready": False, "error": state["error"]}, status_code=503)
        return {"ready": True, "model_version": state["predictor"].version}

    @app.get("/metrics")
    def prom():
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    def predict_geotiff(p: Predictor, da: bytes, db: bytes, transform: str | None, match: bool):
        from rasterio.errors import RasterioIOError
        from rasterio.io import MemoryFile

        if transform:
            raise ApiError(422, "transform_with_geotiff", "transform: not allowed with GeoTIFFs, which carry "
                                                          "their own georeferencing")
        with MemoryFile(da) as fa, MemoryFile(db) as fb:
            try:
                ra, rb = fa.open(), fb.open()
            except RasterioIOError:
                raise ApiError(400, "undecodable", "cannot read GeoTIFF") from None
            with ra, rb:
                for name, ds in (("before", ra), ("after", rb)):
                    if max(ds.width, ds.height) > s.max_side:
                        raise ApiError(413, "too_large", f"{name}: {ds.width}x{ds.height} exceeds the maximum "
                                                         f"side of {s.max_side} px")
                try:
                    geo.check_pair(ra, rb)
                    with slots:
                        res = geo.detect(ra, rb, p, s.cleanup, match_histogram=match)
                        inside = rasterize(res.polygons, res.mask.shape)
                except geo.GeoInputError as e:
                    raise ApiError(422, e.reason, e.detail) from None
                except Exception as e:
                    log.exception("inference failed")
                    raise ApiError(500, "inference_failed", type(e).__name__) from None
        return res, inside

    @app.post("/predict")
    def predict(before: Annotated[UploadFile, File()], after: Annotated[UploadFile, File()],
                include_mask: Annotated[bool, Form()] = False, transform: Annotated[str | None, Form()] = None,
                match_histogram: Annotated[bool | None, Form()] = None):
        t0 = time.perf_counter()
        p: Predictor | None = state["predictor"]
        if not state["ready"] or p is None:
            raise ApiError(503, "not_ready", "model not loaded")
        match = s.match_histogram if match_histogram is None else match_histogram
        (da, fmt_a), (db, fmt_b) = read_bytes(before, "before", s), read_bytes(after, "after", s)
        if fmt_a != fmt_b:
            raise ApiError(422, "format_mismatch", f"before is {fmt_a}, after is {fmt_b}; send two of the same kind")
        if fmt_a == "geotiff":
            res, inside = predict_geotiff(p, da, db, transform, match)
            return respond(p, "geotiff", res.prob, res.mask, res.polygons, res.stats, inside, res.geojson,
                           include_mask, t0, match, image_extra={"crs": res.info.crs.to_string()},
                           changed_area_m2=res.geojson["metadata"]["total_area_m2"],
                           warnings=res.info.warnings)
        affine = parse_transform(transform)
        a, b = decode_image(da, "before", s), decode_image(db, "after", s)
        if a.shape != b.shape:
            raise ApiError(422, "size_mismatch",
                           f"before is {a.shape[1]}x{a.shape[0]}, after is {b.shape[1]}x{b.shape[0]}")
        h, w, _ = a.shape
        if h % TILE or w % TILE:
            raise ApiError(422, "size_not_multiple", f"image is {w}x{h}; both sides must be multiples of {TILE}")
        try:
            with slots:
                if match:
                    a, b = histmatch.histmatch(a), histmatch.histmatch(b)
                pred = p.predict(a, b)
                polys, stats = mask_to_polygons(pred.mask, s.cleanup)
                inside = rasterize(polys, pred.mask.shape)
        except Exception as e:
            log.exception("inference failed")
            raise ApiError(500, "inference_failed", type(e).__name__) from None
        changed_px = int(inside.sum())
        return respond(p, "image", pred.prob, pred.mask, polys, stats, inside,
                       to_geojson(polys, affine, s.pixel_size_m), include_mask, t0, match,
                       changed_area_m2=round(changed_px * s.pixel_size_m**2, 2))

    def respond(p: Predictor, fmt: str, prob: np.ndarray, mask: np.ndarray, polys: list, stats, inside: np.ndarray,
                geojson: dict, include_mask: bool, t0: float, match: bool, changed_area_m2: float,
                image_extra: dict | None = None, warnings: list[str] | None = None) -> JSONResponse:
        h, w = mask.shape
        mean_in = float(prob[inside].astype(np.float32).mean()) if inside.any() else None
        near = float((np.abs(prob.astype(np.float32) - p.threshold) <= NEAR_THRESHOLD).mean())
        latency = time.perf_counter() - t0
        rid = uuid.uuid4().hex
        summary = {
            "buildings": len(polys),
            "changed_pixels": int(inside.sum()),
            "changed_area_m2": changed_area_m2,
            "mean_probability_in_polygons": None if mean_in is None else round(mean_in, 4),
            "near_threshold_share": round(near, 6),
            "invalid_geometries_repaired": stats.invalid_before_repair,
            "latency_ms": round(latency * 1000, 1),
        }
        model_info = {"version": p.version, "file": p.model_path.name, "sha256": p.sha256,
                      "precision": p.meta.get("precision"), "threshold": p.threshold,
                      "threshold_source": str(p.threshold_path), "cleanup": s.cleanup.__dict__,
                      "match_histogram": match,
                      "service_version": app.version}
        clog.write({
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"), "request_id": rid,
            "model_version": p.version, "threshold": p.threshold, "format": fmt, "match_histogram": match,
            "width": w, "height": h,
            "latency_ms": summary["latency_ms"], "buildings": len(polys),
            "mean_prob_in_polygons": summary["mean_probability_in_polygons"],
            "near_threshold_share": summary["near_threshold_share"],
        })
        metrics.latency.observe(latency)
        body = {"request_id": rid, "model": model_info,
                "image": {"width": w, "height": h, "format": fmt, **(image_extra or {})},
                "summary": summary, "geojson": geojson}
        if warnings:
            body["warnings"] = warnings
        if include_mask:
            buf = io.BytesIO()
            Image.fromarray(mask.astype(np.uint8) * 255).save(buf, format="PNG")
            body["mask_png_base64"] = base64.b64encode(buf.getvalue()).decode()
        return JSONResponse(body, headers={"X-Request-ID": rid})

    return app

