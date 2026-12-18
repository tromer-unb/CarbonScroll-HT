#!/usr/bin/env python3
"""Resumable local batch execution on the paired configurations."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse,csv,json,os,shutil,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--method',choices=['eht','race','relax'],required=True)
 p.add_argument('--workers',type=int,default=1);p.add_argument('--threads',type=int,default=1)
 p.add_argument('--nk',type=int,default=256);p.add_argument('--cutoff',type=float,default=11)
 p.add_argument('--device',default='cpu');p.add_argument('--steps',type=int,default=2000)
 p.add_argument('--ids',type=int,nargs='+');p.add_argument('--out',type=Path,required=True)
 a=p.parse_args()
 if a.workers<1 or a.threads<1 or a.nk<2 or a.nk%2: p.error('positive workers/threads and even nk required')
 if a.method=='relax' and a.device!='cpu' and a.workers>1:p.error('Use one worker per GPU.')
 out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
 with (ROOT/'data/manifest_R6_paired_k256.csv').open() as f:ids=[int(r['id']) for r in csv.DictReader(f)]
 if a.ids:
  if not set(a.ids)<=set(ids):p.error('Some requested IDs are not in the curated paired manifest')
  ids=[i for i in ids if i in set(a.ids)]
 settings=dict(method=a.method,nk=a.nk,cutoff=a.cutoff,device=a.device,steps=a.steps)
 mf=out/'settings.json'
 if mf.exists() and json.loads(mf.read_text())!=settings: p.error('Existing output folder has different settings; use a new folder.')
 mf.write_text(json.dumps(settings,indent=2)+'\n')
 env=os.environ.copy()
 for k in ['HUCKELL_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:env[k]=str(a.threads)
 def work(i):
  dest=out/str(i)
  if (dest/'result.json').is_file():return i,'SKIP'
  if dest.exists():
   n=0
   while (out/f'{i}.incomplete.{n}').exists():n+=1
   dest.rename(out/f'{i}.incomplete.{n}')
  cmd=[sys.executable,str(ROOT/'code/rerun_one.py'),'--id',str(i),'--method',a.method,'--out',str(dest),'--nk',str(a.nk),'--cutoff',str(a.cutoff),'--device',a.device,'--steps',str(a.steps)]
  with (out/f'{i}.log').open('w') as log:
   done=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
  return i,'OK' if done.returncode==0 and (dest/'result.json').is_file() else 'FAILED'
 failures=0
 with ThreadPoolExecutor(max_workers=a.workers) as pool:
  for i,status in pool.map(work,ids):
   print(i,status,flush=True);failures+=status=='FAILED'
 if failures:raise SystemExit(f'{failures} failed or incomplete; inspect logs and resume the same command.')
if __name__=='__main__':main()
