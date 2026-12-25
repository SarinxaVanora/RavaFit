"""Independent full production fits, serial versus concurrent on the same host."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import os
import psutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--catalogue", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--workers", choices=(2,3), type=int, default=2)
    args = parser.parse_args()
    harness = Path(__file__).with_name("LoBoFitAcceptance.py")
    with tempfile.TemporaryDirectory(prefix="lobofit-parallel-quality-") as root:
        root = Path(root)

        def convert(label):
            model = root / (label + ".glb")
            report = root / (label + ".json")
            # Measure the harness and solver process together. The Windows
            # private commit measurement is the relevant capacity witness;
            # Linux reports resident and unique memory separately.
            peak_rss = peak_private = 0
            with subprocess.Popen(
                [sys.executable, "-u", str(harness), "--runtime", str(args.runtime),
                 "--catalogue", str(args.catalogue), "--source", str(args.source),
                 "--save-output", str(model), "--save-report", str(report)],
                stdout=subprocess.PIPE, text=True) as process:
                root_process = psutil.Process(process.pid)
                while process.poll() is None:
                    rss = private = 0
                    try:
                        processes = [root_process, *root_process.children(recursive=True)]
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        processes = []
                    for child in processes:
                        try:
                            m = child.memory_info()
                            rss += m.rss
                            private += int(getattr(m, "private", m.vms) if os.name == "nt" else child.memory_full_info().uss)
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            pass
                    peak_rss=max(peak_rss,rss)
                    peak_private=max(peak_private,private)
                    time.sleep(.25)
                output,_ = process.communicate()
                if process.returncode:
                    raise subprocess.CalledProcessError(process.returncode, process.args, output=output)
            print(label, output.strip(), flush=True)
            # Same conservative budget as OrderedFitBatch; source asset size
            # alone is a stricter lower bound than the real prepared workload.
            memory_budget = 5 * 1024**3 // 4 + 16 * args.source.stat().st_size
            print("LOBOFIT_WORKER_MEMORY", json.dumps({
                "label": label, "peak_rss_mib": round(peak_rss / 2**20,1),
                "peak_private_mib": round(peak_private / 2**20,1),
                "estimated_budget_mib": round(memory_budget / 2**20,1),
                "private_kind": "commit" if os.name == "nt" else "uss",
            }), flush=True)
            if max(peak_rss,peak_private) > memory_budget:
                raise RuntimeError(f"{label}: sampled worker memory exceeded the proposed workload budget")
            with model.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            data = json.loads(report.read_text(encoding="utf-8"))
            projection = data["solve"].get("cpu_projection", {})
            if not projection.get("fused_calls", 0) or projection.get("reference_calls", 0):
                raise RuntimeError(f"{label}: production CPU kernel not exercised: {projection}")
            return digest

        started = time.perf_counter()
        serial = [convert("serial-1"), convert("serial-2")]
        serial_time = time.perf_counter() - started
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            parallel = list(pool.map(convert, [f"parallel-{i+1}" for i in range(args.workers)]))
        parallel_time = time.perf_counter() - started
        if len(set(serial + parallel)) != 1:
            raise RuntimeError(f"Parallel fit changed full native output: {serial} vs {parallel}")
        equivalent_serial_seconds=serial_time*args.workers/len(serial)
        print("LOBOFIT_PARALLEL_QUALITY_OK", json.dumps({
            "serial_seconds": serial_time, "serial_jobs": len(serial),
            "equivalent_serial_seconds": equivalent_serial_seconds, "parallel_seconds": parallel_time,
            "speedup": equivalent_serial_seconds / parallel_time, "sha256": serial[0],
            "parallel_jobs": args.workers}), flush=True)
        if parallel_time >= equivalent_serial_seconds * 0.95:
            raise RuntimeError("Parallel fit has not demonstrated a meaningful wall-clock improvement")


if __name__ == "__main__":
    main()
