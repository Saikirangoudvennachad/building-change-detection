"""Load test of the service through the Kubernetes Service, and the zero-downtime rolling update check.

    source scripts/k8s_env.sh
    caffeinate -i uv run python scripts/load_test.py load --concurrency 1 4 8 --duration 60 \
        --out exports/k8s/load.json
    caffeinate -i uv run python scripts/load_test.py rollout --concurrency 4 --out exports/k8s/rollout.json

Each request is POST /predict with one 1024x1024 LEVIR-CD test pair (cycling through the first --pairs pairs,
loaded into memory first). Every request opens a new connection (no keep-alive), because kube-proxy balances
connections, not requests: with keep-alive, all connections of a run can land on one pod. A request counts as
failed on any exception or non-200 status. "load": per concurrency level, --warmup requests per worker are
discarded, then requests are sent for --duration seconds; reported: completed, failed, throughput (pairs/s)
and latency p50/p90/p99 (ms, client side). "rollout": load at one concurrency level while
`kubectl rollout restart deployment/bcd-service` runs --repeats times in a row (10 s of load between);
reported: requests, failures, and each rollout's time.
Both refuse to run unless `pmset -g batt` reports AC Power or while an HPA exists (replicas stay fixed at 2;
`kubectl -n bcd delete hpa bcd-service` first), and record the Colima VM, pod limits and threads.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from os import getpid as os_getpid
from pathlib import Path

import httpx
import numpy as np


def sh(*cmd: str) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def environment() -> dict:
    dep = json.loads(sh("kubectl", "-n", "bcd", "get", "deployment", "bcd-service", "-o", "json"))
    cm = json.loads(sh("kubectl", "-n", "bcd", "get", "configmap", "bcd-config", "-o", "json"))["data"]
    c = dep["spec"]["template"]["spec"]["containers"][0]
    hpa = subprocess.run(["kubectl", "-n", "bcd", "get", "hpa", "-o", "name"], capture_output=True, text=True,
                         check=False).stdout.split()
    return {
        "power": sh("pmset", "-g", "batt").splitlines()[0],
        "colima_vm": next((line for line in sh("colima", "list").splitlines() if line.startswith("bcd ")), None),
        "node_cpus": sh("kubectl", "get", "node", "-o", "jsonpath={.items[0].status.capacity.cpu}"),
        "replicas": dep["spec"]["replicas"],
        "hpa": hpa,
        "resources": c["resources"],
        "onnxruntime_threads": cm.get("BCD_THREADS"),
        "uvicorn_workers_per_pod": 1,
        "model": sh("curl", "-s", "localhost:30080/readyz"),
    }


def _etime_s(t: str) -> int:
    days, _, hms = t.rpartition("-")
    parts = [int(x) for x in hms.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return int(days or 0) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


class HostSampler(threading.Thread):
    """Every 5 s: CPU% (of one core) of the bcd Colima VM, of the other (shared, default) Colima VM, and of
    all other host processes outside this script; plus `kubectl top pods` every 15 s."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stop, self.samples, self.top = threading.Event(), [], []
        vms = []
        for line in sh("ps", "-Ao", "pid=,etime=,comm=").splitlines():
            pid, et, comm = line.split(None, 2)
            if "Virtualization.VirtualMachine" in comm:
                vms.append((_etime_s(et), int(pid)))
        vms.sort()
        # the bcd VM was started for this project and is the youngest VM process
        self.bcd_vm = vms[0][1] if vms else None
        self.other_vms = {p for _, p in vms[1:]}

    def run(self) -> None:
        me, k = os_getpid(), 0
        while not self.stop.wait(5):
            procs = {}
            for line in sh("ps", "-Ao", "pid=,ppid=,%cpu=").splitlines():
                pid, ppid, cpu = line.split()
                procs[int(pid)] = (int(ppid), float(cpu))
            ours = {me}
            for _ in range(3):
                ours |= {p for p, (pp, _) in procs.items() if pp in ours}
            bcd = procs.get(self.bcd_vm, (0, 0.0))[1]
            other_vm = sum(procs[p][1] for p in self.other_vms if p in procs)
            rest = sum(c for p, (_, c) in procs.items()
                       if p not in ours and p != self.bcd_vm and p not in self.other_vms)
            self.samples.append({"bcd_vm": bcd, "other_colima_vm": round(other_vm, 1), "other_host": round(rest, 1)})
            k += 1
            if k % 3 == 0:
                top = subprocess.run(["kubectl", "-n", "bcd", "top", "pods", "--no-headers"], capture_output=True,
                                     text=True, check=False).stdout.split("\n")
                self.top.append([" ".join(t.split()) for t in top if t.strip()])

    def summary(self) -> dict:
        out = {"period_s": 5, "samples": len(self.samples), "kubectl_top_pods": self.top}
        for key in ("bcd_vm", "other_colima_vm", "other_host"):
            v = [x[key] for x in self.samples] or [0.0]
            out[key + "_cpu_percent"] = {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)),
                                         "max": max(v)}
        return out


def load_pairs(data: Path, n: int) -> list[tuple[bytes, bytes]]:
    names = sorted(f.name for f in (data / "test" / "A").iterdir() if f.suffix == ".png")[:n]
    return [((data / "test" / "A" / x).read_bytes(), (data / "test" / "B" / x).read_bytes()) for x in names]


class Load:
    def __init__(self, url: str, pairs: list[tuple[bytes, bytes]], concurrency: int):
        self.url, self.pairs, self.n = url, pairs, concurrency
        self.stop = threading.Event()
        self.records: list[tuple[float, float, bool, str]] = []  # start, latency_s, ok, error
        self.lock = threading.Lock()
        self.warmed = 0  # workers past their warm-up

    def worker(self, wid: int, warmup: int) -> None:
        if warmup <= 0:
            with self.lock:
                self.warmed += 1
        # A new connection per request: kube-proxy balances connections, not requests, so with keep-alive a few
        # long-lived connections can all land on one pod.
        with httpx.Client(timeout=120, limits=httpx.Limits(max_keepalive_connections=0)) as c:
            i = wid
            while not self.stop.is_set():
                a, b = self.pairs[i % len(self.pairs)]
                i += self.n
                t0 = time.perf_counter()
                ok, err = False, ""
                try:
                    r = c.post(f"{self.url}/predict", files={"before": ("a.png", a, "image/png"),
                                                              "after": ("b.png", b, "image/png")})
                    ok = r.status_code == 200
                    err = "" if ok else f"HTTP {r.status_code}"
                except httpx.HTTPError as e:
                    err = type(e).__name__
                dt = time.perf_counter() - t0
                if warmup > 0:
                    warmup -= 1
                    if warmup == 0:
                        with self.lock:
                            self.warmed += 1
                    continue
                with self.lock:
                    self.records.append((t0, dt, ok, err))

    def run(self, seconds: float | None, warmup: int, during=None) -> float:
        threads = [threading.Thread(target=self.worker, args=(w, warmup)) for w in range(self.n)]
        for t in threads:
            t.start()
        # the timed window starts when every worker has finished its warm-up; earlier records are dropped
        while self.warmed < self.n:
            time.sleep(0.02)
        t0 = time.perf_counter()
        with self.lock:
            self.records = [r for r in self.records if r[0] >= t0]
        try:
            if during:
                during()
            if seconds:
                time.sleep(max(0.0, seconds - (time.perf_counter() - t0)))
        finally:
            self.stop.set()
            for t in threads:
                t.join()
        return time.perf_counter() - t0


def summarise(records: list, elapsed: float) -> dict:
    lat = np.array([r[1] for r in records if r[2]]) * 1000
    fails = [r[3] for r in records if not r[2]]
    out = {"completed": len(lat), "failed": len(fails), "errors": sorted(set(fails)),
           "seconds": round(elapsed, 1), "throughput_pairs_per_s": round(len(lat) / elapsed, 3)}
    if len(lat):
        p50, p90, p99 = np.percentile(lat, [50, 90, 99])
        out.update({"p50_ms": round(float(p50), 1), "p90_ms": round(float(p90), 1), "p99_ms": round(float(p99), 1)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["load", "rollout"])
    ap.add_argument("--url", default="http://127.0.0.1:30080")
    ap.add_argument("--data", type=Path, default=Path("data/LEVIR-CD"))
    ap.add_argument("--pairs", type=int, default=32)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--duration", type=float, default=60)
    ap.add_argument("--warmup", type=int, default=3, help="discarded requests per worker")
    ap.add_argument("--repeats", type=int, default=3, help="rollout: restarts in a row, each waited for")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    env = environment()
    if "AC Power" not in env["power"]:
        sys.exit(f"not on AC power ({env['power']!r}); plug in and rerun")
    if env["hpa"]:
        sys.exit("an HPA is active; measure at a fixed replica count: kubectl -n bcd delete hpa bcd-service")
    pairs = load_pairs(args.data, args.pairs)
    result = {"command": " ".join(["uv run python scripts/load_test.py", *sys.argv[1:]]), "environment": env,
              "pairs": args.pairs, "image_size": "1024x1024"}
    if args.mode == "load":
        result["levels"] = []
        for c in args.concurrency:
            load = Load(args.url, pairs, c)
            sampler = HostSampler()
            sampler.start()
            elapsed = load.run(args.duration, args.warmup)
            sampler.stop.set()
            sampler.join()
            row = {"concurrency": c, **summarise(load.records, elapsed), "background": sampler.summary()}
            result["levels"].append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "background"}), flush=True)
            b = row["background"]
            print("   background CPU% median/p90 -- bcd VM {0[median]:.0f}/{0[p90]:.0f}, other Colima VM "
                  "{1[median]:.0f}/{1[p90]:.0f}, other host {2[median]:.0f}/{2[p90]:.0f}; top: {3}".format(
                      b["bcd_vm_cpu_percent"], b["other_colima_vm_cpu_percent"], b["other_host_cpu_percent"],
                      b["kubectl_top_pods"][-1:]), flush=True)
    else:
        c = args.concurrency[0]
        load = Load(args.url, pairs, c)
        info = {}

        def restart() -> None:
            info["rollouts"] = []
            for _ in range(args.repeats):
                time.sleep(10)
                t0 = time.perf_counter()
                sh("kubectl", "-n", "bcd", "rollout", "restart", "deployment/bcd-service")
                status = sh("kubectl", "-n", "bcd", "rollout", "status", "deployment/bcd-service",
                            "--timeout=300s").splitlines()[-1]
                info["rollouts"].append({"status": status, "seconds": round(time.perf_counter() - t0, 1)})
            time.sleep(15)  # old pods finish terminating while load continues

        elapsed = load.run(None, args.warmup, during=restart)
        result["rollout"] = {"concurrency": c, **info, **summarise(load.records, elapsed),
                             "pods_after": sh("kubectl", "-n", "bcd", "get", "pods", "-o", "name").split()}
        print(json.dumps(result["rollout"], indent=2))
    result["power_at_end"] = sh("pmset", "-g", "batt").splitlines()[0]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
