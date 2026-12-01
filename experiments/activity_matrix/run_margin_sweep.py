"""Compare full TF-only fits over signed-prior margins and strengths."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from activity_model import ROOT
from edge_evaluation import evaluate

HERE = Path(__file__).resolve().parent
MARGINS = (0.0, 0.005, 0.02, 0.05)
FRACTIONS = (1e-6, 1e-4, 1e-2)
ACTIVITIES = ('kd_zero', 'free')


def write_summary(path, obj):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj, indent=2) + '\n')
    os.replace(temporary, path)


def fit(directory, name, activity, margin, fraction, split, steps, resume=False,
        size_factor='ratio', dispersion_from=None):
    output, log = directory / f'{name}.pt', directory / f'{name}.log'
    if output.exists():
        if not resume:
            raise FileExistsError(output)
        checkpoint = torch.load(output, map_location='cpu', weights_only=False)
        expected = {'model': 'tf_only', 'activity_mode': activity, 'margin': margin,
                    'prior_fraction': fraction, 'edge_split': split, 'split_seed': 42,
                    'steps': steps, 'size_factor': size_factor}
        if any(checkpoint['config'].get(k) != v for k, v in expected.items()):
            raise ValueError(f'Existing checkpoint has incompatible settings: {output}')
        print('REUSE', name, flush=True)
        return output
    if log.exists():
        if not resume:
            raise FileExistsError(log)
        retry = 1
        while log.exists():
            log = directory / f'{name}.retry{retry}.log'
            retry += 1
    cmd = [sys.executable, '-u', str(HERE / 'train.py'), '--model', 'tf_only',
           '--activity-mode', activity, '--edge-split', split, '--split-seed', '42',
           '--margin', str(margin), '--prior-fraction', str(fraction), '--steps', str(steps),
           '--out', str(output), '--size-factor', size_factor]
    if dispersion_from:
        cmd.extend(['--dispersion-from', str(dispersion_from)])
    print('START', name, flush=True)
    with log.open('x') as handle:
        subprocess.run(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)
    print('DONE', name, flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=10000)
    parser.add_argument('--resume', action='store_true', help='reuse compatible completed fits')
    parser.add_argument('--size-factor', choices=['ratio', 'total'], default='ratio')
    parser.add_argument('--dispersion-from', type=Path, default=None)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('steps must be positive')
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=args.resume)
    summary = {'split_seed': 42, 'steps': args.steps, 'margins': MARGINS,
               'size_factor': args.size_factor, 'dispersion_from': str(args.dispersion_from),
               'prior_fractions': FRACTIONS, 'validation': [], 'selected': [], 'test': [],
               'caveat': 'The test split was inspected in earlier experiments; treat its scores as exploratory.'}
    write_summary(directory / 'summary.json', summary)
    for activity in ACTIVITIES:
        candidates = []
        grid = [(0.0, 0.0)] + [(margin, fraction) for margin in MARGINS for fraction in FRACTIONS]
        for margin, fraction in grid:
            name = f'split_{activity}_m{margin:.3f}_f{fraction:.0e}'
            output = fit(directory, name, activity, margin, fraction, 'split', args.steps, args.resume,
                         args.size_factor, args.dispersion_from)
            score = evaluate(output, 'validation')
            candidates.append(score)
            summary['validation'].append(score)
            write_summary(directory / 'summary.json', summary)
            print('VALIDATION', json.dumps(score), flush=True)
        best = max(candidates, key=lambda row: row['average_precision'])
        summary['selected'].append(best)
        test = evaluate(Path(best['checkpoint']), 'test')
        summary['test'].append(test)
        write_summary(directory / 'summary.json', summary)
        print('SELECTED TEST', json.dumps(test), flush=True)
        fit(directory, f'all_{activity}_selected', activity, best['margin'],
            best['prior_fraction'], 'all', args.steps, args.resume, args.size_factor, args.dispersion_from)
    print('COMPLETE', directory, flush=True)


if __name__ == '__main__':
    main()
