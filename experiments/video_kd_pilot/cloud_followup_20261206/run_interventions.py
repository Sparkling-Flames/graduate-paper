"""Two prespecified follow-up interventions, using the unchanged fixed student."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--pixels', type=Path, required=True)
    p.add_argument('--c01-logits', type=Path, required=True)
    p.add_argument('--centered-targets', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--script', type=Path, default=Path(__file__).parent / 'training_extension/fixed_student_kd.py')
    p.add_argument('--seed', type=int, default=20261121)
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plan = dict(seed=args.seed, folds=list(range(4)), epochs=60, temperature=2,
                conditions=['C01_lambda05', 'centered_feature_beta1'],
                parallel_jobs=args.jobs, threads_per_job=args.threads,
                purpose='development-only single-seed independent interventions')
    (args.output / 'planned_grid.json').write_text(json.dumps(plan, indent=2)+'\n')

    def run_one(fold, condition):
        name = f'fold{fold}_{condition}_seed{args.seed}'
        folder, log = args.output / name, args.output / (name+'.log')
        command = [sys.executable, str(args.script), '--repo', str(args.repo),
                   '--pixels', str(args.pixels), '--output', str(folder), '--fold', str(fold),
                   '--seed', str(args.seed), '--threads', str(args.threads), '--temperature', '2']
        if condition == 'C01_lambda05':
            command += ['--lambda-kd', '.5', '--teacher-logits', str(args.c01_logits)]
        else:
            cache = args.centered_targets / f'centered_targets_fold{fold}.npz'
            if not cache.is_file():
                raise FileNotFoundError(cache)
            command += ['--lambda-kd', '0', '--feature-weight', '1', '--teacher-features', str(cache)]
        started = time.monotonic()
        with log.open('w', encoding='utf-8') as stream:
            completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        result = dict(fold=fold, condition=condition, returncode=completed.returncode,
                      seconds=time.monotonic()-started, folder=str(folder), log=str(log), command=command)
        if completed.returncode == 0:
            result.update(json.loads((folder/'done.json').read_text()))
        print(json.dumps(result), flush=True)
        return result

    records = []
    jobs = [(fold, condition) for fold in range(4) for condition in plan['conditions']]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for future in as_completed([pool.submit(run_one, *job) for job in jobs]):
            records.append(future.result())
            (args.output/'grid_results.json').write_text(json.dumps(records, indent=2)+'\n')
    if any(item['returncode'] for item in records):
        raise SystemExit('An intervention failed; inspect its log before reporting results')


if __name__ == '__main__':
    main()
