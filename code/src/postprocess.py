from pathlib import Path
import argparse,csv,json,hashlib,time,traceback,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from ase.io import read
R=Path(__file__).resolve().parents[1];S=R.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,data):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(data,indent=2,allow_nan=False));t.replace(p)
def folder(row):return (S/row['initial']).parent/'mace_d3'
def load(row):
 d=folder(row);p=d/'result.json'
 if not p.exists():return d,None,None,'WAITING_RELAX'
 m=json.loads(p.read_text())
 if m['status']!='CONVERGED':return d,None,None,m['status']
 q=d/'relaxed.xyz';h=sha(q);assert h==m['relaxed_sha256']
 a=read(q);assert list(a.pbc)==[False,False,True] and len(a)==int(row['natoms'])
 return d,a,h,'CONVERGED'
def race_task(row):
 import calculate_race_scrolls as r
 d,a,h,status=load(row)
 if a is None:return row['id'],status
 dest=d/'race.json'
 if dest.exists():
  x=json.loads(dest.read_text())
  if x['status']=='OK' and x['geometry_sha256']==h:return row['id'],'OK'
 try:
  r.init_worker(True);f=r.race.compute_descriptor(a);v={k:float(f[k]) for k in r.NAMES}
  assert np.isfinite(list(v.values())).all()
  dump(dest,dict(status='OK',geometry_sha256=h,features=v))
  return row['id'],'OK'
 except Exception as e:
  dump(dest,dict(status='ERROR',geometry_sha256=h,error=str(e)));traceback.print_exc();return row['id'],'ERROR'
SP=None
def huck_task(row):
 import calculate_huckell_scrolls as huck
 global SP
 d,a,h,status=load(row)
 if a is None:return row['id'],status
 p=d/'race.json'
 if not p.exists():return row['id'],'WAITING_RACE'
 v=json.loads(p.read_text())
 if v['status']!='OK' or v['geometry_sha256']!=h:return row['id'],'RACE_NOT_OK'
 dest=d/'huckell.json'
 if dest.exists():
  x=json.loads(dest.read_text())
  if x['status']=='OK' and x['geometry_sha256']==h:return row['id'],'OK'
 try:
  if SP is None:SP=huck.spline_table(11.);huck.validate_integrals(SP,11.)
  f=huck.features(a,11.,SP,8)
  dump(dest,dict(status='OK',geometry_sha256=h,features=f))
  return row['id'],'OK'
 except Exception as e:
  dump(dest,dict(status='ERROR',geometry_sha256=h,error=str(e)));traceback.print_exc();return row['id'],'ERROR'
def export():
 import calculate_race_scrolls as r
 import calculate_huckell_scrolls as h
 rows=list(csv.DictReader(open(R/'manifest.csv')));fields=list(rows[0])+['mace_status','mace_energy_eV','mace_energy_per_atom_eV','mace_d3_eV','mace_fmax_eV_A','mace_steps','relaxed_sha256','race_status']+['race_'+k for k in r.NAMES]+['huckell_status']+['huckell_'+k for k in h.FIELDS if k!='status']
 p=R/'results/manifest_R6.csv';tmp=p.with_suffix('.tmp')
 from collections import Counter
 count=Counter()
 with tmp.open('w') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for row in rows:
   d=folder(row);m=json.loads((d/'result.json').read_text()) if (d/'result.json').exists() else {}
   row.update(mace_status=m.get('status','PENDING'),mace_energy_eV=m.get('energy_total_eV'),mace_energy_per_atom_eV=m.get('energy_per_atom_eV'),mace_d3_eV=m.get('energy_d3_eV'),mace_fmax_eV_A=m.get('fmax_eV_A'),mace_steps=m.get('steps'),relaxed_sha256=m.get('relaxed_sha256'))
   for tag in ['race','huckell']:
    x=json.loads((d/(tag+'.json')).read_text()) if (d/(tag+'.json')).exists() else {}
    valid=m.get('status')=='CONVERGED' and x.get('geometry_sha256')==m.get('relaxed_sha256')
    row[tag+'_status']=x.get('status','PENDING') if valid else 'PENDING'
    if valid and x.get('status')=='OK':row.update({tag+'_'+k:v for k,v in x['features'].items() if k!='status'})
   count.update([f"mace_{row['mace_status']}",f"race_{row['race_status']}",f"huckell_{row['huckell_status']}"]);w.writerow(row)
 tmp.replace(p)
 # Also provide the original one-CIF-per-row format for paired a/b analysis.
 with p.open() as f:long=list(csv.DictReader(f))
 grouped={}
 for row in long:grouped.setdefault(row["CIF"],{})[row["axis"]]=row
 assert len(grouped)==1234 and all(set(v)=={"a","b"} for v in grouped.values())
 wide=R/"results/manifest_R6_wide.csv";temp=wide.with_suffix(".tmp")
 keys=[k for k in fields if k not in ("CIF","axis")]
 with temp.open("w") as f:
  w=csv.writer(f);w.writerow(["CIF"]+[f"R6_{ax}_{k}" for ax in "ab" for k in keys])
  for cif,d in grouped.items():w.writerow([cif]+[d[ax][k] for ax in "ab" for k in keys])
 temp.replace(wide)
 dump(R/"results/status.json",dict(count));print(dict(count),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['race','huckell','export']);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=6);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 if a.stage=='export':export()
 else:
  rows=[r for r in csv.DictReader(open(R/'manifest.csv')) if int(r['id'])%a.shards==a.shard]
  for row in rows:
   d=folder(row);p=d/"result.json"
   if not p.exists():raise RuntimeError("Missing relaxation attempt: "+str(d))
   m=json.loads(p.read_text())
   if a.stage=="huckell" and m["status"]=="CONVERGED" and not (d/"race.json").exists():raise RuntimeError("Missing RACE attempt: "+str(d))
  from collections import Counter
  count=Counter();start=time.monotonic()
  with ProcessPoolExecutor(max_workers=a.workers) as ex:
   for i,(id,status) in enumerate(ex.map(race_task if a.stage=='race' else huck_task,rows,chunksize=1),1):
    count[status]+=1;print(a.stage,i,len(rows),id,status,round(time.monotonic()-start,1),flush=True)
  dump(R/'results'/f'{a.stage}_{a.shard}.json',dict(count));print(dict(count),flush=True)
