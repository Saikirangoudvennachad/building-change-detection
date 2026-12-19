"""Inference speed, file size and peak memory: PyTorch (CPU, MPS), ONNX Runtime Python (CPU) and the C++
program (ONNX Runtime C++, CPU), FP32 and INT8, U-Net and SegFormer.

    caffeinate -i uv run python scripts/benchmark.py --threads 4 10 --out exports/benchmark.json

Method
  * Input: the first test pair (sorted name), normalised once; timings exclude PNG decode/preprocess,
    except the C++ "e2e" numbers, which time the whole program path (decode, preprocess, forward,
    threshold, PNG encode) for one 1024x1024 pair.
  * "tile" = forward pass on one 256x256 tile (batch 1); "pair" = forward pass on all 16 tiles of a
    1024x1024 pair as one batch.
  * Each configuration runs in its own fresh process: --warmup untimed runs, then --runs timed runs.
    Reported: median and p90 (linear interpolation) in ms.
  * MPS: torch.mps.synchronize() after each forward, inside the timed region.
  * Peak memory: the process's peak resident set size (getrusage ru_maxrss) at the end of the runs. It
    includes the interpreter and runtime libraries, so it compares processes, not models alone. For MPS,
    GPU allocations are not in RSS, so peak memory is not reported for MPS.
  * Refuses to run unless `pmset -g batt` reports AC Power; the line is recorded in the output.
  * Background load: every 5 s a sampler sums the CPU% (ps) of all processes outside this benchmark's own
    process tree; the samples and their median/p90/max are recorded, in % of one core.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["siamese_unet", "segformer_b0"]
VARIANTS = ["fp32", "int8_dynamic", "int8_static"]
TILE = 256
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def sh(*cmd: str) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def power_source() -> str:
    return sh("pmset", "-g", "batt").splitlines()[0]


def hardware() -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()}
    if sys.platform == "darwin":
        for key in ("machdep.cpu.brand_string", "hw.ncpu", "hw.perflevel0.physicalcpu", "hw.perflevel1.physicalcpu",
                    "hw.memsize"):
            try:
                info[key] = sh("sysctl", "-n", key)
            except subprocess.CalledProcessError:
                pass
    return info


def first_test_pair(data: Path) -> tuple[Path, Path]:
    from PIL import Image  # noqa: F401  (checked early: the child processes need it)

    names = sorted(p.name for p in (data / "test" / "A").glob("*.png"))
    return data / "test" / "A" / names[0], data / "test" / "B" / names[0]


def tiles(path: Path) -> np.ndarray:
    """PNG -> [n, 3, 256, 256] float32, same normalisation and tile order as bcd.data / the C++ program."""
    from PIL import Image

    with Image.open(path) as im:
        img = np.asarray(im.convert("RGB"), dtype=np.uint8)
    h, w, _ = img.shape
    out = [((img[y:y + TILE, x:x + TILE].astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
           for y in range(0, h, TILE) for x in range(0, w, TILE)]
    return np.ascontiguousarray(np.stack(out))


class LoadSampler(threading.Thread):
    """CPU% of every process outside this process and its children, summed, every `period` seconds."""

    def __init__(self, period: float = 5.0):
        super().__init__(daemon=True)
        self.period, self.samples, self.stop = period, [], threading.Event()

    def run(self) -> None:
        me = os.getpid()
        while not self.stop.wait(self.period):
            rows = [r.split(None, 2) for r in sh("ps", "-Ao", "pid=,ppid=,%cpu=").splitlines()]
            procs = {int(p): (int(pp), float(c)) for p, pp, c in rows}
            ours = {me}
            for _ in range(3):  # children and grandchildren (uv/python/bcd_infer)
                ours |= {p for p, (pp, _) in procs.items() if pp in ours}
            self.samples.append(round(sum(c for p, (_, c) in procs.items() if p not in ours), 1))


def timed(fn, warmup: int, runs: int) -> list[float]:
    for _ in range(warmup):
        fn()
    ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ms.append((time.perf_counter() - t0) * 1000)
    return ms


def peak_rss() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024


def child(args: argparse.Namespace) -> dict:
    """One configuration, in this (fresh) process."""
    a, b = tiles(Path(args.before)), tiles(Path(args.after))
    if args.backend == "ort-python":
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = args.threads
        sess = ort.InferenceSession(args.model_path, opts, providers=["CPUExecutionProvider"])

        def fwd(x, y):
            return sess.run(["logits"], {"before": x, "after": y})[0]
        sync = None
    else:
        import torch

        from bcd.engine import load_checkpoint

        torch.set_num_threads(args.threads)
        device = torch.device(args.backend.removeprefix("pytorch-"))
        model = load_checkpoint(Path(args.model_path), device)[0]  # drop the checkpoint dict
        model.eval()
        a, b = torch.from_numpy(a).to(device), torch.from_numpy(b).to(device)
        sync = torch.mps.synchronize if device.type == "mps" else None

        def fwd(x, y):
            with torch.inference_mode():
                out = model(x, y)
            if sync:
                sync()
            return out
    res = {
        "tile_ms": timed(lambda: fwd(a[:1], b[:1]), args.warmup, args.runs),
        "pair_ms": timed(lambda: fwd(a, b), args.warmup, args.runs),
        "tiles_per_pair": int(a.shape[0]),
    }
    if sync is None:
        res["peak_rss_bytes"] = peak_rss()
    return res


def summarise(ms: list[float]) -> dict:
    q = np.percentile(ms, [50, 90])
    return {"median": round(float(q[0]), 3), "p90": round(float(q[1]), 3), "n": len(ms),
            "mean": round(statistics.fmean(ms), 3)}


def print_tables(res: dict) -> None:
    names = {"siamese_unet": "U-Net", "segformer_b0": "SegFormer"}
    backends = {"pytorch-cpu": "PyTorch CPU", "pytorch-mps": "PyTorch MPS", "ort-python": "ORT Python CPU",
                "ort-cpp": "ORT C++ CPU"}
    variants = {"fp32": "FP32", "int8_dynamic": "INT8 dynamic", "int8_static": "INT8 static"}
    for threads in sorted({r["threads"] for r in res["rows"] if r["threads"]}):
        print(f"\n{threads} threads (MPS rows: GPU)\n")
        print("| Model | Variant | Backend | File | Tile median / p90 (ms) | Pair median / p90 (ms) "
              "| C++ end-to-end pair median / p90 (ms) | Peak RSS |")
        print("|---|---|---|---|---|---|---|---|")
        for r in res["rows"]:
            if r["threads"] not in (threads, None):
                continue
            e2e = f"{r['e2e_pair_ms']['median']:.0f} / {r['e2e_pair_ms']['p90']:.0f}" if "e2e_pair_ms" in r else "—"
            rss = f"{r['peak_rss_bytes'] / 2**20:.0f} MiB" if r.get("peak_rss_bytes") else "not measured"
            print(f"| {names[r['model']]} | {variants[r['variant']]} | {backends[r['backend']]} | {r['file_bytes'] / 1e6:.2f} MB "
                  f"| {r['tile_ms']['median']:.1f} / {r['tile_ms']['p90']:.1f} "
                  f"| {r['pair_ms']['median']:.0f} / {r['pair_ms']['p90']:.0f} | {e2e} | {rss} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data/LEVIR-CD")
    ap.add_argument("--exports", type=Path, default=ROOT / "exports")
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    ap.add_argument("--binary", type=Path, default=ROOT / "cpp/build/bcd_infer")
    ap.add_argument("--threads", type=int, nargs="+", default=[4, 10])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--out", type=Path, default=ROOT / "exports/benchmark.json")
    ap.add_argument("--table", type=Path, help="print the markdown tables from an existing benchmark JSON and exit")
    # internal: run one configuration in this process
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--backend", help=argparse.SUPPRESS)
    ap.add_argument("--model-path", help=argparse.SUPPRESS)
    ap.add_argument("--before", help=argparse.SUPPRESS)
    ap.add_argument("--after", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.table:
        print_tables(json.loads(args.table.read_text()))
        return
    if args.child:
        args.threads = args.threads[0]
        print(json.dumps(child(args)))
        return

    for k in ("data", "exports", "runs_dir", "binary", "out"):
        setattr(args, k, getattr(args, k).resolve())
    power = power_source()
    if "AC Power" not in power:
        sys.exit(f"not on AC power ({power!r}); plug in and rerun")
    before, after = first_test_pair(args.data)

    configs = []  # (model, variant, backend, threads, model_path)
    for m in MODELS:
        ckpt = args.runs_dir / m / "best.pt"
        configs.append((m, "fp32", "pytorch-mps", None, ckpt))
        for t in args.threads:
            configs.append((m, "fp32", "pytorch-cpu", t, ckpt))
            for v in VARIANTS:
                onnx = args.exports / m / v / "model.onnx"
                configs.append((m, v, "ort-python", t, onnx))
                configs.append((m, v, "ort-cpp", t, onnx))

    sampler = LoadSampler()
    sampler.start()
    rows = []
    for m, v, backend, t, path in configs:
        if backend == "ort-cpp":
            out = subprocess.run(
                [str(args.binary), "--model", str(path), "--before", str(before), "--after", str(after),
                 "--out", str(args.out.parent / "bench_mask.png"), "--threads", str(t),
                 "--bench", str(args.runs), "--warmup", str(args.warmup)],
                check=True, capture_output=True, text=True).stdout
        else:
            out = subprocess.run(
                [sys.executable, __file__, "--child", "--backend", backend, "--model-path", str(path),
                 "--before", str(before), "--after", str(after), "--threads", str(t or 1),
                 "--warmup", str(args.warmup), "--runs", str(args.runs)],
                check=True, capture_output=True, text=True, cwd=ROOT).stdout
        raw = json.loads(out.strip().splitlines()[-1])
        row = {"model": m, "variant": v, "backend": backend, "threads": t,
               "file_bytes": path.stat().st_size, "file": str(path.relative_to(ROOT)),
               "tile_ms": summarise(raw["tile_ms"]), "pair_ms": summarise(raw["pair_ms"]),
               "peak_rss_bytes": raw.get("peak_rss_bytes")}
        if "e2e_ms" in raw:
            row["e2e_pair_ms"] = summarise(raw["e2e_ms"])
        rows.append(row)
        print(f"{m:13s} {v:13s} {backend:12s} threads={t!s:4s} tile {row['tile_ms']['median']:8.2f} ms "
              f"(p90 {row['tile_ms']['p90']:8.2f})  pair {row['pair_ms']['median']:9.2f} ms "
              f"(p90 {row['pair_ms']['p90']:9.2f})", flush=True)

    sampler.stop.set()
    sampler.join()
    load = sampler.samples or [0.0]
    import onnxruntime
    import torch

    result = {
        "command": " ".join(["uv run python scripts/benchmark.py", *sys.argv[1:]]),
        "power_at_start": power,
        "power_at_end": power_source(),
        "background_cpu_percent": {"median": float(np.median(load)), "p90": float(np.percentile(load, 90)),
                                   "max": max(load), "period_s": sampler.period, "samples": load},
        "hardware": hardware(),
        "versions": {"torch": torch.__version__, "onnxruntime": onnxruntime.__version__},
        "input_pair": [str(before.relative_to(ROOT)), str(after.relative_to(ROOT))],
        "warmup": args.warmup,
        "runs": args.runs,
        "rows": rows,
    }
    args.out.write_text(json.dumps(result, indent=2))
    print(f"background CPU% (median/p90/max): {np.median(load):.0f}/{np.percentile(load, 90):.0f}/{max(load):.0f}")
    print(f"power at start: {power}\npower at end:   {result['power_at_end']}\nwrote {args.out}")


if __name__ == "__main__":
    main()
