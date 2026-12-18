#!/usr/bin/env python3
"""Portable single-configuration replay/variants. Never overwrites frozen data."""
import os,sys,argparse,json,hashlib
from pathlib import Path
os.environ.setdefault('HUCKELL_THREADS','4')
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'code/src'))
import numpy as np,pandas as pd
from ase.io import read,write
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--id',type=int,default=694);p.add_argument('--input',type=Path,help='optional custom XYZ/CIF')
 p.add_argument('--method',choices=['race','eht','relax'],required=True)
 p.add_argument('--nk',type=int,default=256);p.add_argument('--cutoff',type=float,default=11.)
 p.add_argument('--device',default='cpu');p.add_argument('--steps',type=int,default=2000)
 p.add_argument('--out',type=Path,required=True,help='new directory, must not exist')
 args=p.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
 d=pd.read_csv(R/'code/manifest.csv').set_index('id');row=d.loc[args.id]
 initial=R/row['initial'];relaxed=initial.parent/'mace_d3/relaxed.xyz'
 geom=args.input if args.input else (initial if args.method=='relax' else relaxed)
 a=read(geom);a.pbc=(False,False,True)
 assert set(a.get_chemical_symbols())=={'C'} and len(a)>0
 meta=dict(id=args.id,method=args.method,input=str(geom),geometry_sha256=sha(geom),natoms=len(a))
 if args.method=='race':
  import calculate_race_scrolls as cr
  cr.init_worker(True); desc=cr.race.compute_descriptor(a)
  pd.DataFrame([{f'race_{k}':v for k,v in desc.items()}]).to_csv(out/'race.csv',index=False)
  meta['n_features']=len(desc)
 elif args.method=='eht':
  assert args.nk>=2 and args.nk%2==0 and args.cutoff>0
  import calculate_huckell_scrolls as h
  import safe_neighbors_1d as safe
  h.neighbor_list=safe.neighbor_list
  from electronic_dense import metrics,dos
  ks=np.arange(args.nk//2+1)/args.nk;w=np.full(len(ks),2.);w[[0,-1]]=1.
  part=h.prepare(a,args.cutoff,h.spline_table(args.cutoff))
  E=np.array([h.eig_at_k(part,len(a),k) for k in ks])
  res=metrics(E,w,len(a));grid=np.linspace(-5,5,1001);ef=res['fermi_eV']
  np.savez_compressed(out/'spectrum.npz',k_fraction=ks,k_weights=w,eigenvalues_eV=E,fermi_eV=ef,energy_minus_fermi_eV=grid,dos_sigma050_states_eV_atom=dos(E,w,len(a),ef,grid,.05),dos_sigma150_states_eV_atom=dos(E,w,len(a),ef,grid,.15))
  meta.update(nk=args.nk,cutoff_A=args.cutoff,K=1.75,weighted=True,features=res)
 elif args.method=='relax':
  from ase.calculators.mixing import SumCalculator
  from ase.optimize import LBFGS
  from mace.calculators import mace_mp
  from dftd3.ase import DFTD3
  mod=R/'models/macempa0mediummodel'
  def calc(dtype):
   m=mace_mp(model=str(mod),device=args.device,default_dtype=dtype,dispersion=False)
   return SumCalculator([m,DFTD3(method='PBE',damping='d3bj',atm=False,cache_api=True)])
  a.calc=calc('float32');opt=LBFGS(a,logfile=str(out/'pre.log'),trajectory=str(out/'pre.traj'),maxstep=.08);opt.run(fmax=.045,steps=args.steps)
  a.calc=calc('float64');opt2=LBFGS(a,logfile=str(out/'polish.log'),trajectory=str(out/'polish.traj'),maxstep=.08);opt2.run(fmax=.05,steps=250)
  ff=float(np.linalg.norm(a.get_forces(),axis=1).max());en=float(a.get_potential_energy())
  write(out/'relaxed.xyz',a);meta.update(model_sha256=sha(mod),energy_eV=en,energy_per_atom_eV=en/len(a),fmax_eV_A=ff,converged=ff<=.05,pre_steps=opt.nsteps,polish_steps=opt2.nsteps)
 (out/'result.json').write_text(json.dumps(meta,indent=2,default=float)+'\n');print(json.dumps(meta,indent=2,default=float))
if __name__=='__main__':main()
