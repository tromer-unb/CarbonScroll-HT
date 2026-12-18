#!/usr/bin/env python3
"""Dense, restartable EHT screening on frozen MACE+D3 geometries."""
import os,sys,csv,json,hashlib,time,traceback,math
from pathlib import Path
from collections import Counter
import numpy as np
from ase.io import read
import calculate_huckell_scrolls as h
import safe_neighbors_1d as safe
h.neighbor_list=safe.neighbor_list
R=Path(__file__).resolve().parents[1]; S=R.parent; C=R/'results/curated'; O=C/'electronic_dense'
NK=256; KS=np.arange(NK//2+1,dtype=float)/NK
W=np.full(len(KS),2.);W[[0,-1]]=1.
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic_json(p,x):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)
def atomic_npz(p,**kw):
    t=p.with_suffix('.tmp')
    with t.open('wb') as f:np.savez_compressed(f,**kw)
    t.replace(p)
def readcsv(p):
    with p.open() as f:return list(csv.DictReader(f))
def atomic_csv(p,header,rows):
    t=p.with_suffix('.tmp')
    with t.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=header);w.writeheader();w.writerows(rows)
    t.replace(p)
def setup():
    return dict(nk_full=NK,mesh='Gamma-centered; 129 nonnegative k, weights 1/2/.. /2/1',cutoff_A=11.,K=1.75,weighted=True,spin_degenerate=True,orbitals='C 2s,2px,2py,2pz',quadrature=list(h.QUAD),sigma_eV=[.05,.15],energy_window_eV=[-5.,5.],dos_step_eV=.01,pbc=[False,False,True],source_sha256=sha(Path(__file__)),huckell_sha256=sha(Path(h.__file__)),neighbors_sha256=sha(Path(safe.__file__)),manifest_sha256=sha(C/'manifest_R6_paired.csv'))
def metrics(E,w,n):
    occ,ef=h.weighted_occupations(E,w,4*n)
    wn=w/w.sum()
    assert abs(np.sum(occ*wn[:,None])-4*n)<1e-5
    en=float(np.sum(E*occ*wn[:,None]))
    v=E[:,2*n-1];c=E[:,2*n]
    g=float(c.min()-v.max())
    vals=dict(electronic_energy_eV=en,electronic_energy_per_atom_eV=en/n,fermi_eV=ef,sampled_gap_eV=max(0.,g),sampled_indirect_gap_signed_eV=g,sampled_direct_gap_eV=float(np.min(c-v)),vbm_fixed_band_eV=float(v.max()),cbm_fixed_band_eV=float(c.min()),occupied_bandwidth_eV=float(ef-E.min()),orbitals=4*n,electrons=4*n)
    for sig in [.05,.15]:
        vals['dos_at_fermi_sigma'+str(round(sig*1000))+'_states_eV_atom']=float(np.sum(2*wn[:,None]*np.exp(-.5*((E-ef)/sig)**2))/(n*sig*np.sqrt(2*np.pi)))
    return vals
def dos(E,w,n,ef,grid,sig):
    D=np.zeros(len(grid))
    for ek,wk in zip(E,w):
        x=ek-ef;x=x[(x>=grid[0]-8*sig)&(x<=grid[-1]+8*sig)]
        D+=wk*np.exp(-.5*((grid[:,None]-x[None,:])/sig)**2).sum(axis=1)
    return D*2/(w.sum()*n*sig*np.sqrt(2*np.pi))
def work(row,sp,settings):
    id=row['id'];n=int(row['natoms']);d=O/'systems'/id;d.mkdir(exist_ok=True)
    dest=d/'result.json'; spec=d/'spectrum.npz'; ck=d/'checkpoint.npz'
    geom=(S/row['initial']).parent/'mace_d3'/'relaxed.xyz';g=sha(geom)
    assert g==row['relaxed_sha256']
    if dest.exists() and spec.exists():
        old=json.loads(dest.read_text())
        if old['status'] in ('OK','REVIEW_REFERENCE') and old['geometry_sha256']==g and old['settings']==settings and sha(spec)==old['spectrum_sha256']:
            print('SKIP',id,old['status'],flush=True);return old['status']
    a=read(geom);assert len(a)==n and list(a.pbc)==[False,False,True] and set(a.numbers)=={6}
    assert np.isfinite(a.positions).all()
    start=time.monotonic();print('BEGIN',id,row['CIF'],row['axis'],n,flush=True)
    E=np.empty((len(KS),4*n));done=0
    if ck.exists():
        with np.load(ck,allow_pickle=False) as z:
            assert str(z['geometry_sha256'])==g and str(z['settings_sha256'])==hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
            done=int(z['done']);E[:done]=z['eigenvalues_eV'];assert 0<=done<=len(KS) and np.isfinite(E[:done]).all()
        print('RESUME',id,done,flush=True)
    key=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
    parts=h.prepare(a,11.,sp)
    for j in range(done,len(KS)):
        E[j]=h.eig_at_k(parts,n,float(KS[j]))
        if (j+1)%8==0 or j+1==len(KS):
            atomic_npz(ck,eigenvalues_eV=E[:j+1],done=j+1,geometry_sha256=g,settings_sha256=key)
        if (j+1)%32==0 or j+1==len(KS):print('K',id,j+1,len(KS),flush=True)
    assert np.isfinite(E).all()
    dense=metrics(E,W,n);coarse=metrics(E[::2],W[::2],n)
    # Recompute old 8 midpoint mesh from exactly included k values.
    ref=metrics(E[[16,48,80,112]],np.ones(4),n)
    de=abs(ref['electronic_energy_per_atom_eV']-float(row['huckell_electronic_energy_per_atom_eV']))
    dg=abs(ref['sampled_gap_eV']-float(row['huckell_sampled_gap_eV']))
    df=abs(ref['fermi_eV']-float(row['huckell_fermi_eV']))
    status='OK' if de<1e-7 and dg<1e-6 and df<1e-6 else 'REVIEW_REFERENCE'
    grid=np.linspace(-5.,5.,1001);D05=dos(E,W,n,dense['fermi_eV'],grid,.05);D15=dos(E,W,n,dense['fermi_eV'],grid,.15)
    assert np.isfinite(D05).all() and np.isfinite(D15).all()
    assert abs(D05[500]-dense['dos_at_fermi_sigma50_states_eV_atom'])<1e-9
    assert abs(D15[500]-dense['dos_at_fermi_sigma150_states_eV_atom'])<1e-9
    delta_gap=abs(dense['sampled_gap_eV']-coarse['sampled_gap_eV'])
    delta_signed=abs(dense['sampled_indirect_gap_signed_eV']-coarse['sampled_indirect_gap_signed_eV'])
    delta_fermi=abs(dense['fermi_eV']-coarse['fermi_eV'])
    delta_dos=abs(dense['dos_at_fermi_sigma50_states_eV_atom']-coarse['dos_at_fermi_sigma50_states_eV_atom'])
    atomic_npz(spec,k_fraction=KS,k_weights=W,eigenvalues_eV=E,fermi_eV=dense['fermi_eV'],energy_minus_fermi_eV=grid,dos_sigma050_states_eV_atom=D05,dos_sigma150_states_eV_atom=D15)
    result=dict(id=id,CIF=row['CIF'],axis=row['axis'],natoms=n,status=status,geometry_sha256=g,settings=settings,spectrum_sha256=sha(spec),features=dense,coarse128=coarse,reference8=ref,reference_energy_diff_eV_atom=de,reference_gap_diff_eV=dg,reference_fermi_diff_eV=df,delta_gap_128_256_eV=delta_gap,delta_signed_gap_128_256_eV=delta_signed,delta_fermi_128_256_eV=delta_fermi,delta_dos50_128_256=delta_dos,needs_k_refinement=bool(delta_signed>.01 or delta_fermi>.01 or delta_dos>.01),elapsed_s=time.monotonic()-start)
    atomic_json(dest,result);ck.unlink(missing_ok=True)
    print('DONE',id,status,'gap',dense['sampled_gap_eV'],'delta_gap',delta_gap,'time',result['elapsed_s'],flush=True)
    return status
FIELDS=['status','nkpoints','electronic_energy_eV','electronic_energy_per_atom_eV','fermi_eV','sampled_gap_eV','sampled_indirect_gap_signed_eV','sampled_direct_gap_eV','vbm_fixed_band_eV','cbm_fixed_band_eV','occupied_bandwidth_eV','orbitals','electrons','dos_at_fermi_sigma50_states_eV_atom','dos_at_fermi_sigma150_states_eV_atom','delta_gap_128_256_eV','delta_signed_gap_128_256_eV','delta_fermi_128_256_eV','delta_dos50_128_256','needs_k_refinement','reference_energy_diff_eV_atom','reference_gap_diff_eV','reference_fermi_diff_eV','spectrum_file','spectrum_sha256']
def export(rows,settings):
    out=[];counts=Counter();lookup={}
    for r in rows:
        d=O/'systems'/r['id'];p=d/'result.json';s=d/'spectrum.npz'
        v={k:'' for k in FIELDS};v['status']='PENDING'
        if p.exists():
            q=json.loads(p.read_text());v['status']=q.get('status','ERROR')
            if v['status'] in ('OK','REVIEW_REFERENCE'):
                assert q['geometry_sha256']==r['relaxed_sha256'] and q['settings']==settings and sha(s)==q['spectrum_sha256']
                for k in FIELDS:
                    if k in q['features']:v[k]=q['features'][k]
                    elif k in q:v[k]=q[k]
                v['nkpoints']=NK;v['spectrum_file']=str(s.relative_to(C))
        counts[v['status']]+=1
        lookup[(r['CIF'],r['axis'])]=v
        out.append(r|{'huckell_k256_'+k:x for k,x in v.items()})
    atomic_csv(O/'manifest_R6_paired_k256.csv',list(out[0]),out)
    wide=readcsv(C/'manifest_R6_wide.csv')
    for r in wide:
        for a in ('a','b'):
            r.update({'R6_'+a+'_huckell_k256_'+k:v for k,v in lookup[(r['CIF'],a)].items()})
    atomic_csv(O/'manifest_R6_wide_k256.csv',list(wide[0]),wide)
    atomic_json(O/'status.json',dict(total=len(rows),counts=dict(counts),complete_pairs=sum(lookup[(r['CIF'],'a')]['status']==lookup[(r['CIF'],'b')]['status']=='OK' for r in wide),settings=settings))
    print('EXPORT',dict(counts),flush=True)
def main():
    rows=readcsv(C/'manifest_R6_paired.csv');assert len(rows)==2464 and len({r['CIF'] for r in rows})==1232
    settings=setup()
    if sys.argv[1]=='export':export(rows,settings);return
    part=int(sys.argv[1]);ids=set((O/f'ids_{part}.txt').read_text().split())
    sp=h.spline_table(11.);h.validate_integrals(sp,11.)
    counts=Counter()
    for r in rows:
        if r['id'] not in ids:continue
        try:status=work(r,sp,settings)
        except Exception as e:
            traceback.print_exc()
            atomic_json(O/'systems'/r['id']/'result.json',dict(id=r['id'],status='ERROR',error=repr(e),geometry_sha256=r['relaxed_sha256'],settings=settings))
            status='ERROR'
        counts[status]+=1
    atomic_json(O/f'part_{part}_summary.json',dict(counts));print('PART DONE',part,dict(counts),flush=True)
if __name__=='__main__':main()

