"""Two independent full production fits, serial versus concurrent on the same host."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--catalogue", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    harness = Path(__file__).with_name("LoBoFitAcceptance.py")
    with tempfile.TemporaryDirectory(prefix="lobofit-parallel-quality-") as root:
        root = Path(root)

        def convert(label):
            model = root / (label + ".glb")
            report = root / (label + ".json")
            result = subprocess.run(
                [sys.executable, "-u", str(harness), "--runtime", str(args.runtime),
                 "--catalogue", str(args.catalogue), "--source", str(args.source),
                 "--save-output", str(model), "--save-report", str(report)],
                stdout=subprocess.PIPE, text=True, check=True)
            print(label, result.stdout.strip(), flush=True)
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
        with ThreadPoolExecutor(max_workers=2) as pool:
            parallel = list(pool.map(convert, ["parallel-1", "parallel-2"]))
        parallel_time = time.perf_counter() - started
        if len(set(serial + parallel)) != 1:
            raise RuntimeError(f"Parallel fit changed full native output: {serial} vs {parallel}")
        print("LOBOFIT_PARALLEL_QUALITY_OK", json.dumps({
            "serial_seconds": serial_time, "parallel_seconds": parallel_time,
            "speedup": serial_time / parallel_time, "sha256": serial[0],
            "parallel_jobs": 2}), flush=True)
        if parallel_time >= serial_time * 0.95:
            raise RuntimeError("Parallel fit has not demonstrated a meaningful wall-clock improvement")


if __name__ == "__main__":
    main()
