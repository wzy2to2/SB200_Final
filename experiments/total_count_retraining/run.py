"""Run total-count retraining on two GPUs in an existing Slurm allocation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=args.resume)
    lock_file = (directory / 'run.lock').open('a')
    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '0,1').split(',')
    if len(visible) < 2:
        raise RuntimeError('This runner needs two allocated GPUs')
    prepared = directory / 'inputs/dispersion_total.pt'
    if not prepared.exists():
        raise FileNotFoundError(f'Prepare shared inputs first: {prepared}')
    scalar = directory / 'scalar_tf_only_g_prior'
    initial = directory / 'activity_initial'
    margin = directory / 'activity_margin_tf_only'
    commands = {
        'scalar': [sys.executable, '-u', str(ROOT / 'experiments/tf_only_g_prior/sweep.py'),
                   '--run-dir', str(scalar), '--steps', '20000', '--size-factor', 'total',
                   '--dispersion-from', str(prepared)],
        'activity_initial': [sys.executable, '-u', str(ROOT / 'experiments/activity_matrix/run_sweep.py'),
                             '--run-dir', str(initial), '--sweep-steps', '2000', '--final-steps', '10000',
                             '--size-factor', 'total', '--dispersion-from', str(prepared)],
        'activity_margin': [sys.executable, '-u', str(ROOT / 'experiments/activity_matrix/run_margin_sweep.py'),
                            '--run-dir', str(margin), '--steps', '10000', '--size-factor', 'total',
                            '--dispersion-from', str(prepared)],
    }
    for stage, path in [('scalar', scalar), ('activity_initial', initial), ('activity_margin', margin)]:
        if args.resume and (path / 'summary.json').exists():
            commands[stage].append('--resume')
    state = {'hostname': socket.gethostname(), 'slurm_job': os.environ.get('SLURM_JOB_ID'),
             'size_factor': 'total', 'gpus': visible[:2], 'cpu_threads_per_worker': 2,
             'prepared_inputs': str(prepared), 'commands': commands, 'tasks': {}, 'status': 'planned'}
    (directory / 'plan.json').write_text(json.dumps(state, indent=2) + '\n')
    if args.plan_only:
        print(json.dumps(state, indent=2))
        return
    guard = threading.Lock()

    def update(stage, content):
        with guard:
            state['tasks'][stage] = dict(content)
            state['status'] = 'running'
            temp = directory / 'status.tmp'
            temp.write_text(json.dumps(state, indent=2) + '\n')
            os.replace(temp, directory / 'status.json')

    def run_command(stage, gpu, command):
        environment = os.environ.copy()
        environment.update(CUDA_VISIBLE_DEVICES=visible[gpu], OMP_NUM_THREADS='2',
                           MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2')
        log = directory / f'{stage}.log'
        retry = 1
        while log.exists():
            log = directory / f'{stage}.retry{retry}.log'
            retry += 1
        record = {'status': 'running', 'gpu': visible[gpu], 'command': command,
                  'started': datetime.now().astimezone().isoformat(), 'log': str(log)}
        update(stage, record)
        print(f'START {stage} GPU={visible[gpu]}', flush=True)
        with log.open('x') as handle:
            completed = subprocess.run(command, cwd=ROOT, env=environment,
                                       stdout=handle, stderr=subprocess.STDOUT)
        record.update(status='complete' if completed.returncode == 0 else 'failed',
                      exit_code=completed.returncode, finished=datetime.now().astimezone().isoformat())
        update(stage, record)
        if completed.returncode:
            raise RuntimeError(f'{stage} failed; inspect {log}')
        print(f'DONE {stage}', flush=True)

    def first_worker():
        run_command('scalar', 0, commands['scalar'])
        run_command('activity_initial', 0, commands['activity_initial'])
        for architecture in ('tf_only', 'sigma'):
            for activity in ('kd_zero', 'free'):
                source = initial / f'final_split_{architecture}_{activity}.pt'
                output = initial / f'wald_{architecture}_{activity}.pt'
                if output.exists() and args.resume:
                    continue
                command = [sys.executable, '-u', str(ROOT / 'experiments/activity_matrix/conditional_wald.py'),
                           str(source), '--out', str(output)]
                run_command(f'conditional_wald_{architecture}_{activity}', 0, command)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(first_worker),
                   pool.submit(run_command, 'activity_margin', 1, commands['activity_margin'])]
        errors = []
        for future in futures:
            try:
                future.result()
            except Exception as exc:
                errors.append(str(exc))
    if errors:
        state.update(status='failed', errors=errors)
        (directory / 'status.json').write_text(json.dumps(state, indent=2) + '\n')
        raise RuntimeError('; '.join(errors))
    comparison = [sys.executable, '-u', str(HERE / 'compare.py'), '--run-dir', str(directory)]
    if not (args.resume and (directory / 'comparison/report.html').exists()):
        try:
            run_command('comparison', 0, comparison)
        except Exception as exc:
            state.update(status='failed', errors=[str(exc)])
            (directory / 'status.json').write_text(json.dumps(state, indent=2) + '\n')
            raise
    state['status'] = 'complete'
    (directory / 'status.json').write_text(json.dumps(state, indent=2) + '\n')
    print(f'COMPLETE {directory}', flush=True)


if __name__ == '__main__':
    main()
