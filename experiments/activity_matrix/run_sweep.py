"""Run a fixed prior-strength sweep and refit selected models on one GPU."""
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
GRID = (0.0, 1e-6, 1e-4, 1e-2)
MODELS = ('tf_only', 'sigma')
ACTIVITIES = ('kd_zero', 'free')


def run_fit(directory, name, model, activity, fraction, split, steps,
            size_factor='ratio', dispersion_from=None, resume=False):
    output = directory / f'{name}.pt'
    log = directory / f'{name}.log'
    if output.exists():
        if not resume:
            raise FileExistsError(output)
        saved = torch.load(output, map_location='cpu', weights_only=False)
        expected = {'model': model, 'activity_mode': activity, 'prior_fraction': fraction,
                    'edge_split': split, 'steps': steps, 'size_factor': size_factor}
        if any(saved['config'].get(k) != v for k, v in expected.items()):
            raise ValueError(f'Incompatible checkpoint: {output}')
        print('REUSE', name, flush=True)
        return output
    if log.exists():
        if not resume:
            raise FileExistsError(log)
        retry = 1
        while log.exists():
            log = directory / f'{name}.retry{retry}.log'
            retry += 1
    command = [sys.executable, '-u', str(HERE / 'train.py'), '--model', model,
               '--activity-mode', activity, '--edge-split', split, '--split-seed', '42',
               '--prior-fraction', str(fraction), '--steps', str(steps),
               '--w-level', 'perturbation', '--out', str(output), '--size-factor', size_factor]
    if dispersion_from:
        command.extend(['--dispersion-from', str(dispersion_from)])
    print('START', name, flush=True)
    with log.open('x') as handle:
        subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=True)
    print('DONE', name, flush=True)
    return output


def write_json(path, obj):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj, indent=2) + '\n')
    os.replace(temporary, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--sweep-steps', type=int, default=2000)
    p.add_argument('--final-steps', type=int, default=10000)
    p.add_argument('--size-factor', choices=['ratio', 'total'], default='ratio')
    p.add_argument('--dispersion-from', type=Path, default=None)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=args.resume)
    results = {'split_seed': 42, 'grid': GRID, 'sweep_steps': args.sweep_steps,
               'size_factor': args.size_factor, 'dispersion_from': str(args.dispersion_from),
               'final_steps': args.final_steps, 'validation': [], 'selected': [], 'test': []}
    write_json(directory / 'summary.json', results)
    for model in MODELS:
        for activity in ACTIVITIES:
            candidates = []
            for fraction in GRID:
                name = f'sweep_{model}_{activity}_{fraction:.0e}'
                output = run_fit(directory, name, model, activity, fraction, 'split', args.sweep_steps,
                                 args.size_factor, args.dispersion_from, args.resume)
                score = evaluate(output, 'validation')
                candidates.append(score)
                results['validation'].append(score)
                write_json(directory / 'summary.json', results)
                print('VALIDATION', json.dumps(score), flush=True)
            best = max(candidates, key=lambda s: s['average_precision'])
            fraction = best['prior_fraction']
            results['selected'].append(best)
            write_json(directory / 'summary.json', results)
            name = f'final_split_{model}_{activity}'
            output = run_fit(directory, name, model, activity, fraction, 'split', args.final_steps,
                             args.size_factor, args.dispersion_from, args.resume)
            score = evaluate(output, 'test')
            results['test'].append(score)
            write_json(directory / 'summary.json', results)
            print('TEST', json.dumps(score), flush=True)
            run_fit(directory, f'final_all_{model}_{activity}', model, activity,
                    fraction, 'all', args.final_steps, args.size_factor, args.dispersion_from, args.resume)
    print('COMPLETE', directory, flush=True)


if __name__ == '__main__':
    main()
