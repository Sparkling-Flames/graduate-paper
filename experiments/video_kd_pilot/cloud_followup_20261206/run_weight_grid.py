"""Run the prespecified CPU-paired development grid; no test data evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
import time

DEFAULT_SCRIPT=Path(__file__).resolve().parent/'training_extension/fixed_student_kd.py'


def run_one(fold,weight,*,script,repo,pixels,output,threads,seed):
    name=f'fold{fold}_lambda{weight:g}_seed{seed}'
    folder=output/name
    log=output/f'{name}.log'
    command=[sys.executable,str(script),'--repo',str(repo),'--pixels',str(pixels),
             '--output',str(folder),'--fold',str(fold),'--seed',str(seed),
             '--lambda-kd',str(weight),'--temperature','2','--epochs','60',
             '--threads',str(threads)]
    started=time.monotonic()
    with log.open('w',encoding='utf-8') as f:
        completed=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
    result=dict(fold=fold,lambda_kd=weight,returncode=completed.returncode,
                seconds=time.monotonic()-started,folder=str(folder),log=str(log))
    if completed.returncode==0:
        result.update(json.loads((folder/'done.json').read_text()))
    print(json.dumps(result),flush=True)
    return result


def main(repo,pixels,output,jobs=2,threads=4,seed=20261121,script=DEFAULT_SCRIPT):
    repo,pixels,output,script=(Path(p).resolve() for p in (repo,pixels,output,script))
    output.mkdir(parents=True,exist_ok=True)
    scope=json.loads((pixels.parent/'pixel_scope.json').read_text())
    assert scope['decoded_clips']==924 and not scope['holdout_decoded']
    grid=[(fold,weight) for fold in range(4) for weight in [0.,.5,.1,.25]]
    (output/'planned_grid.json').write_text(json.dumps(dict(
        seed=seed,epochs=60,temperature=2,folds=list(range(4)),
        weights=[0.,.1,.25,.5],parallel_jobs=jobs,threads_per_job=threads,
        purpose='same-CPU paired development screening; no held-out/external evaluation',
    ),indent=2))
    records=[]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for future in as_completed([pool.submit(run_one,*job,script=script,repo=repo,
                pixels=pixels,output=output,threads=threads,seed=seed) for job in grid]):
            records.append(future.result())
            (output/'grid_results.json').write_text(json.dumps(records,indent=2))
    if any(r['returncode'] for r in records):raise SystemExit('At least one run failed; inspect individual logs')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True,help='Repository root')
    parser.add_argument('--pixels',type=Path,required=True,
                        help='Pixel cache; pixel_scope.json must be in the same directory')
    parser.add_argument('--output',type=Path,required=True,help='Directory for the 16-run grid')
    parser.add_argument('--jobs',type=int,default=2,help='Concurrent training jobs (default: 2)')
    parser.add_argument('--threads',type=int,default=4,help='CPU threads per job (default: 4)')
    parser.add_argument('--seed',type=int,default=20261121,help='Paired student seed')
    parser.add_argument('--script',type=Path,default=DEFAULT_SCRIPT,
                        help='Trainer script (default: adjacent training_extension/fixed_student_kd.py)')
    args=parser.parse_args()
    if args.jobs<1 or args.threads<1:parser.error('--jobs and --threads must be positive')
    main(args.repo,args.pixels,args.output,args.jobs,args.threads,args.seed,args.script)
