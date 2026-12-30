"""Benchmark the single authored production runtime twice from untouched inputs.

This deliberately executes the same full convert RPC path twice with the same dependencies,
thread settings and inputs. The acceptance harness enforces clearance; the final
serialized model must be byte-identical across the repeat measurement.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--catalogue', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    harness = Path(__file__).with_name('LoBoFitAcceptance.py')
    with tempfile.TemporaryDirectory(prefix='lobofit-performance-') as tmp:
        metrics = {}
        digests = {}
        for label, runtime in (('first', args.runtime), ('second', args.runtime)):
            model = Path(tmp) / (label + '.glb')
            report = Path(tmp) / (label + '.json')
            print(f'LOBOFIT_PERFORMANCE_START {label}', flush=True)
            run = subprocess.run([sys.executable, '-u', str(harness), '--runtime', str(runtime),
                                  '--catalogue', str(args.catalogue), '--source', str(args.source),
                                  '--save-output', str(model), '--save-report', str(report)], capture_output=False, stdout=subprocess.PIPE,
                                 text=True, check=True)
            print(run.stdout, end='', flush=True)
            line = next(row for row in run.stdout.splitlines() if row.startswith('LOBOFIT_NEOLITHE_FULL_RPC_OK '))
            metrics[label] = json.loads(line.split(' ', 1)[1])
            if json.loads(report.read_text(encoding='utf-8'))['solve'].get('geometry_driver') != 'authored_shared_native_field':
                raise RuntimeError('Benchmark did not exercise the shared authored driver')
            with model.open('rb') as f:
                digests[label] = hashlib.file_digest(f, 'sha256').hexdigest()
        if digests['first'] != digests['second']:
            raise RuntimeError(f'Serialized model differs: {digests}')
        print('LOBOFIT_PERFORMANCE_EXACT', json.dumps(dict(
            first_seconds=metrics['first']['seconds'], second_seconds=metrics['second']['seconds'], sha256=digests['first'],
        ), sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
