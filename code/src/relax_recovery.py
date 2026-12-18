from pathlib import Path
import argparse,csv,hashlib,json,time,traceback,os
import numpy as np
from ase.io import read,write
from ase.optimize import LBFGS
from ase.calculators.mixing import SumCalculator
from ase.neighborlist import neighbor_list
from mace.calculators import mace_mp
from dftd3.ase import DFTD3
import torch
from importlib.metadata import version
R=Path(__file__).resolve().parents[1];S=R.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic_json(p,x):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False));tmp.replace(p)
def atomic_xyz(p,a):
 tmp=p.with_suffix('.tmp');write(tmp,a,format='extxyz',write_results=False);tmp.replace(p)
class TypedSum(SumCalculator):
 def __init__(self,calcs,dtype):
  super().__init__(calcs);self.dtype=dtype
 def calculate(self,*args,**kw):
  torch.set_default_dtype(self.dtype)
  return super().calculate(*args,**kw)
def main():
 p=argparse.ArgumentParser();p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=4);p.add_argument('--pilot',action='store_true');p.add_argument('--device',default='cuda');p.add_argument('--steps',type=int,default=2000);p.add_argument('--max-atoms',type=int,default=600);p.add_argument('--cpu-recovery',action='store_true');p.add_argument('--large-pilot',action='store_true');p.add_argument('--threads',type=int,default=2);p.add_argument('--ids-file');args=p.parse_args()
 print("START",os.uname().nodename,"threads",args.threads,flush=True)
 torch.set_num_threads(args.threads)
 torch.set_num_interop_threads(1)
 if args.device=='cuda':
  assert torch.cuda.is_available(),'GPU unavailable, no implicit CPU fallback'
  print('GPU',torch.cuda.get_device_name(0),torch.__version__,flush=True)
 model=R/'models/macempa0mediummodel'
 mc64=mace_mp(model=str(model),device=args.device,default_dtype='float64',dispersion=False)
 mc=mace_mp(model=str(model),device=args.device,default_dtype='float32',dispersion=False)
 d3=DFTD3(method='PBE',damping='d3bj',atm=False,cache_api=True)
 calc=TypedSum([mc,d3],torch.float32);check=TypedSum([mc64,d3],torch.float64)
 meta=dict(model='MACE-MPA-0 medium',sha256=sha(model),dispersion='PBE-D3(BJ), ATM off',dtype='float32 pre-relax; float64 final',pbc=[False,False,True],fixed_axial_cell=True,optimizer='LBFGS',fmax_eV_A=.05,maxstep_A=.08,versions={k:version(k) for k in ['ase','mace-torch','torch','dftd3']})
 rows=list(csv.DictReader(open(R/'manifest.csv')));assert len(rows)==2468
 if args.pilot:rows=[max(rows,key=lambda x:int(x['natoms']))] if args.large_pilot else rows[:2]
 elif args.ids_file:
  ids={int(x) for x in Path(args.ids_file).read_text().split()};rows=[r for r in rows if int(r['id']) in ids]
 else:rows=[r for r in rows if int(r['id'])%args.shards==args.shard and (args.cpu_recovery or int(r['natoms'])<=args.max_atoms)]
 for row in rows:
  base=S/row['initial'];assert sha(base)==row['initial_sha256'];folder=(R/'results'/('pilot_large_cpu' if args.large_pilot else 'pilot_mixed')/str(row['id'])) if args.pilot else base.parent/'mace_d3';folder.mkdir(parents=True,exist_ok=True)
  out=folder/'result.json';cp=folder/'checkpoint.xyz'
  if out.exists():
   prev=json.loads(out.read_text())
   if prev.get('status')=='CONVERGED' and prev.get('initial_sha256')==row['initial_sha256'] and prev.get('settings')==meta and sha(folder/'relaxed.xyz')==prev['relaxed_sha256']:continue
   if prev.get('settings')!=meta or prev.get('initial_sha256')!=row['initial_sha256']:raise ValueError('settings changed: '+str(folder))
  print('BEGIN',row['id'],row['CIF'],row['axis'],row['natoms'],flush=True)
  start=time.monotonic()
  try:
   a=read(cp if cp.exists() else base);assert len(a)==int(row['natoms']) and list(a.pbc)==[False,False,True]
   a.calc=calc;e0=float(a.get_potential_energy())
   if args.pilot:
    force=a.get_forces().copy();a.calc=check;f64=a.get_forces().copy()
    error=float(abs(force-f64).max());print("FP32_FORCE_MAX_DIFF",error,flush=True);assert error<.01
    a.calc=calc
   opt=LBFGS(a,logfile=str(folder/'relax.log'),maxstep=.08,memory=30)
   opt.attach(lambda:atomic_xyz(cp,a),interval=20)
   opt.run(fmax=.045,steps=(2 if args.large_pilot else 10 if args.pilot else args.steps))
   n32=opt.nsteps;a.calc=check;fm64=float(np.linalg.norm(a.get_forces(),axis=1).max());n64=0
   if not args.pilot and fm64>.05:
    polish=LBFGS(a,logfile=str(folder/'polish.log'),maxstep=.04,memory=30);polish.attach(lambda:atomic_xyz(cp,a),interval=20);polish.run(fmax=.05,steps=250);n64=polish.nsteps
   a.wrap();ef=float(a.get_potential_energy());F=a.get_forces();fm=float(np.linalg.norm(F,axis=1).max())
   torch.set_default_dtype(torch.float64);em=float(mc64.get_potential_energy(a));ed=float(d3.get_potential_energy(a));assert abs(em+ed-ef)<1e-5
   assert np.isfinite(F).all() and np.isfinite(ef)
   status='CONVERGED' if fm<=.05 else 'PILOT' if args.pilot else 'MAX_STEPS'
   final=folder/('relaxed.xyz' if status=='CONVERGED' else 'last.xyz');atomic_xyz(final,a);atomic_xyz(cp,a)
   i,d=neighbor_list('id',a,1.85);coord=np.bincount(i,minlength=len(a))
   rec=dict(row,settings=meta,status=status,steps=n32+n64,steps_fp32=n32,steps_fp64=n64,initial_energy_eV=e0,energy_total_eV=ef,energy_per_atom_eV=ef/len(a),energy_mace_eV=em,energy_d3_eV=ed,fmax_eV_A=fm,min_distance_A=float(d.min()) if len(d) else None,undercoordinated=int(sum(coord<3)),overcoordinated=int(sum(coord>3)),elapsed_s=time.monotonic()-start)
   if status=='CONVERGED':rec['relaxed_sha256']=sha(final)
   atomic_json(out,rec)
   print(row['id'],row['CIF'],row['axis'],status,'steps',opt.nsteps,'fmax',fm,'D3',ed,'seconds',rec['elapsed_s'],flush=True)
  except Exception as e:
   traceback.print_exc();atomic_json(out,dict(row,status='ERROR',error=str(e),settings=meta));print(row['id'],'ERROR',str(e),flush=True)
   if args.pilot:raise
   if args.device=='cuda':torch.cuda.empty_cache()
if __name__=='__main__':main()
