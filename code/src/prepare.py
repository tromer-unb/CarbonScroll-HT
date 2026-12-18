from pathlib import Path
import csv,json,hashlib,shutil,tarfile
from collections import Counter
from ase.io import read
R=Path(__file__).resolve().parents[1];S=R.parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rows=list(csv.DictReader(open(S/'scrolls/manifest.csv')))
assert len(rows)==len(list((S/'CIFs').glob('*.cif')))==1234
assert len(set(r['CIF'] for r in rows))==len(rows)
out=[]
for r in rows:
 for ax in 'ab':
  pre=f'R6_{ax}';p=S/'scrolls'/Path(r['CIF']).stem/f'{ax}_R6_N2'/'scroll.xyz'
  a=read(p);assert len(a)==int(r[pre+'_natoms']) and list(a.pbc)==[False,False,True]
  assert set(a.get_chemical_symbols())=={'C'} and a.info['radius_A']==6 and a.info['turns']==2
  out.append(dict(id=len(out),CIF=r['CIF'],axis=ax,initial=str(p.relative_to(S)),natoms=len(a),initial_sha256=digest(p),CIF_sha256=digest(S/'CIFs'/r['CIF']),initial_status=r[pre+'_status']))
with (R/'manifest.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
print('verified',len(out),'atoms min/max',min(x['natoms'] for x in out),max(x['natoms'] for x in out),'status',Counter(x['initial_status'] for x in out),flush=True)
# Save the old index and completed numerical summaries, not old geometries/trajectories.
archive=R/'results/legacy_index_and_results.tar.gz'
with tarfile.open(archive,'w:gz') as t:
 for p in [*list((S/'scrolls').glob('manifest*')),S/'README_CLUSTER.md',*list((S/'logs').glob('*')),*list((S/'scrolls').glob('*/*/cycforce/result.json'))]:
  if p.is_file():t.add(p,arcname=str(p.relative_to(S)))
# Delete only generated radius folders and obsolete CycForce optimization outputs in this project.
removed=[];cyc=[]
for r in rows:
 p=S/'scrolls'/Path(r['CIF']).stem
 for ax in 'ab':
  for rad in [4,8,10,12,14]:
   d=p/f'{ax}_R{rad}_N2'
   if d.is_dir():
    removed.append(str(d.relative_to(S)));shutil.rmtree(d)
  d=p/f'{ax}_R6_N2'/'cycforce'
  if d.is_dir():cyc.append(str(d.relative_to(S)));shutil.rmtree(d)
for p in (S/'scrolls').glob('manifest_cycforce*'):
 if p.is_file():p.unlink()
# replace wide index with R6-only columns
cols=['CIF']+[k for k in rows[0] if k.startswith(('R6_a_','R6_b_'))]
with (S/'scrolls/manifest.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(rows)
assert len(list((S/'scrolls').glob('*/*/scroll.xyz')))==len(out)
(R/'results/cleanup.json').write_text(json.dumps(dict(CIFs=len(rows),R6=len(out),removed_other_radius_dirs=len(removed),removed_cycforce_dirs=len(cyc),paths=removed,cycforce_paths=cyc,archive=str(archive)),indent=2))
print('CLEANUP',len(removed),len(cyc),flush=True)
