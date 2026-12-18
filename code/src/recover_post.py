#!/usr/bin/env python3
"""Validated recovery; preserve successful MACE/RACE/EHT records."""
import os,csv,json,hashlib,argparse,traceback,time
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import postprocess as p
import safe_neighbors_1d as safe
import numpy as np
R=p.R
def rows():return list(csv.DictReader(open(R/'manifest.csv')))
def state(row,tag):
    f=p.folder(row)/(tag+'.json' if tag!='mace' else 'result.json')
    return json.loads(f.read_text()).get('status','PENDING') if f.exists() else 'PENDING'
def init():
    import calculate_huckell_scrolls as h
    import calculate_race_scrolls as r
    h.neighbor_list=safe.neighbor_list
    r.fast_nl=safe.RaceNeighbors
def pilot():
    import calculate_huckell_scrolls as h
    import calculate_race_scrolls as r
    from ase.neighborlist import neighbor_list
    allrows=rows()
    good=next(x for x in allrows if state(x,'huckell')=='OK' and int(x['natoms'])<500)
    d,a,sha,_=p.load(good)
    old=neighbor_list('ijSD',a,11.,self_interaction=True);new=safe.pairs(a,11.,True)
    def ordered(x):
        i,j,s,D=x;ix=np.lexsort((s[:,2],j,i));return i[ix],j[ix],s[ix],D[ix]
    for x,y in zip(ordered(old),ordered(new)):np.testing.assert_allclose(x,y,rtol=0,atol=1e-10)
    print('PAIR_MATCH',len(new[0]),flush=True)
    orig=json.loads((d/'huckell.json').read_text())['features'];ref=json.loads((d/'race.json').read_text())['features']
    init();sp=h.spline_table(11.);h.validate_integrals(sp,11.)
    got=h.features(a,11.,sp,8)
    for k,v in orig.items():
        if isinstance(v,(float,int)):np.testing.assert_allclose(got[k],v,rtol=1e-7,atol=1e-7,err_msg=k)
    r.init_worker(True);f=r.race.compute_descriptor(a)
    np.testing.assert_allclose([f[k] for k in r.NAMES],[ref[k] for k in r.NAMES],rtol=0,atol=1e-10)
    print('REFERENCE_MATCH',good['id'],got['electronic_energy_per_atom_eV'],flush=True)
    failed=next(x for x in allrows if state(x,'huckell')=='ERROR')
    _,a,_,_=p.load(failed);v=h.features(a,11.,sp,8)
    assert v['status']=='OK'
    print('FAILED_CASE_RECOVERABLE',failed['id'],v['electronic_energy_per_atom_eV'],flush=True)
    failed_r=next(x for x in allrows if state(x,'race')=='ERROR')
    _,a,_,_=p.load(failed_r);f=r.race.compute_descriptor(a);assert np.isfinite([f[k] for k in r.NAMES]).all()
    print('RACE_FAILED_CASE_RECOVERABLE',failed_r['id'],flush=True)
    p.dump(R/'results/recovery_pilot.json',dict(status='OK',backend='int64 cKDTree exact 1D images',source_sha256=p.sha(Path(safe.__file__)),huckell_script_sha256=p.sha(Path(h.__file__))))
def worker(row):
    if state(row,'mace')!='CONVERGED':return row['id'],'NOT_CONVERGED'
    _,s=p.race_task(row)
    if s!='OK':return row['id'],'RACE_'+s
    _,s=p.huck_task(row);return row['id'],'HUCKELL_'+s
def run(scope,workers):
    stamp=json.loads((R/'results/recovery_pilot.json').read_text());assert stamp['source_sha256']==p.sha(Path(safe.__file__))
    rr=rows()
    if scope=='existing':rr=[r for r in rr if int(r['id'])%6 not in (1,5)]
    elif scope=='remaining':rr=[r for r in rr if int(r['id'])%6 in (1,5)]
    todo=[r for r in rr if state(r,'mace')=='CONVERGED' and (state(r,'race')!='OK' or state(r,'huckell')!='OK')]
    print('RECOVERY',scope,'pending',len(todo),flush=True)
    c=Counter()
    with ProcessPoolExecutor(max_workers=workers,initializer=init) as ex:
        for i,(id,s) in enumerate(ex.map(worker,todo,chunksize=1),1):
            print(i,len(todo),id,s,flush=True);c[s]+=1
    print('DONE',dict(c),flush=True)
    p.dump(R/'results'/f'recovery_{scope}.json',dict(c))
def main():
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['pilot','existing','remaining','all','export']);a.add_argument('--workers',type=int,default=4);v=a.parse_args()
    if v.stage=='pilot':pilot()
    elif v.stage=='export':p.export()
    else:run(v.stage,v.workers)
if __name__=='__main__':main()

