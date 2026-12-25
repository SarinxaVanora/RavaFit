"""Benchmark two production runtimes from the same untouched outfit and catalogue.

This deliberately executes both full convert RPC paths with the same dependencies,
thread settings and inputs. The acceptance harness enforces clearance; the final
serialized model must be byte-identical for an execution-only optimisation.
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
    parser.add_argument('--baseline-runtime', type=Path, required=True)
    parser.add_argument('--candidate-runtime', type=Path, required=True)
    parser.add_argument('--catalogue', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--require-parallel-rows', action='store_true', help='Verify the candidate actually exercises two-thread exact projection rows')
    args = parser.parse_args()
    harness = Path(__file__).with_name('LoBoFitAcceptance.py')
    with tempfile.TemporaryDirectory(prefix='lobofit-performance-') as tmp:
        metrics = {}
        digests = {}
        for label, runtime in (('baseline', args.baseline_runtime), ('candidate', args.candidate_runtime)):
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
            if label == 'candidate' and args.require_parallel_rows:
                projection = json.loads(report.read_text(encoding='utf-8'))['solve']['cpu_projection']
                if projection.get('parallel_row_calls',0)<=0 or projection.get('reference_calls',0):
                    raise RuntimeError(f'Exact parallel rows were not exercised: {projection}')
                print('LOBOFIT_PARALLEL_ROWS_EXERCISED', json.dumps(projection), flush=True)
            with model.open('rb') as f:
                digests[label] = hashlib.file_digest(f, 'sha256').hexdigest()
        if digests['baseline'] != digests['candidate']:
            raise RuntimeError(f'Serialized model differs: {digests}')
        print('LOBOFIT_PERFORMANCE_EXACT', json.dumps(dict(
            baseline_seconds=metrics['baseline']['seconds'], candidate_seconds=metrics['candidate']['seconds'],
            speedup=metrics['baseline']['seconds']/metrics['candidate']['seconds'], sha256=digests['baseline'],
        ), sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
