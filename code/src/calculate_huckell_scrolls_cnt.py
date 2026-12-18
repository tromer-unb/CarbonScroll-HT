#!/usr/bin/env python3
"""Periodic extended Huckel screening using PyYAeHMOP 0.4.0.
Energy-only accelerated equivalent of its non-spin-polarized Hamiltonian.
All configurations are checkpointed, exported in manifest_RACE.csv order.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]=os.environ.get("HUCKELL_THREADS","6")
import argparse,csv,hashlib,json,sqlite3,sys,time,traceback
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg.lapack import get_lapack_funcs
from ase.io import read
from ase.neighborlist import neighbor_list
BASE=Path(__file__).resolve().parent
ROOT=BASE/"scrolls"
REPO=BASE/"PyYAeHMOP"
sys.path.insert(0,str(REPO))
from pyaehmop.basis import make_basis,read_parameter_table,Shell
from pyaehmop.structure_io import from_ase_atoms,build_kmesh
from pyaehmop.overlap import overlap_block
from pyaehmop.engine import coupling,periodic
from pyaehmop.spectra import weighted_occupations
from importlib.metadata import version
import subprocess
CONFIGS=[(r,a) for r in (4,6,8,10,12,14) for a in "ab"]
QUAD=(24,20,12)
FIELDS=["status","error","electronic_energy_eV","electronic_energy_per_atom_eV","fermi_eV",
        "sampled_gap_eV","sampled_indirect_gap_signed_eV","sampled_direct_gap_eV",
        "vbm_fixed_band_eV","cbm_fixed_band_eV","dos_at_fermi_states_eV_atom",
        "occupied_bandwidth_eV","orbitals","electrons","nkpoints","cutoff_A"]
PARAM={"z":6,"valence":4.,"shells":[Shell(2,0,-20.316,(2.037,),(1.,)),Shell(2,1,-13.670,(1.777,3.249),(.640,.412))]}
K=2.8
PARAM_TABLE={"C":PARAM}
from ase import Atoms
BASIS=make_basis(from_ase_atoms(Atoms("C",positions=[[0,0,0]]),"C",parameter_table=PARAM_TABLE).atoms)
assert [o.label for o in BASIS]==["s","px","py","pz"]
EPS=np.array([o.energy for o in BASIS])
F4=coupling(EPS,K,False)
HEGVD=get_lapack_funcs("hegvd",dtype=np.complex128)
def hashfile(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()
def scalar_integrals(r):
    s=overlap_block(BASIS,BASIS,np.array([0.,0.,r]),QUAD)
    return np.array([s[0,0],s[0,3],s[3,0],(s[1,1]+s[2,2])/2,s[3,3]])
def spline_table(cutoff):
    grid=np.linspace(.05,cutoff+0.01,int(np.ceil((cutoff+.01-.05)/.005))+1)
    table=np.array([scalar_integrals(r) for r in grid])
    sp=CubicSpline(grid,table,axis=0,extrapolate=False)
    return sp
def blocks_rotated(d,sp):
    r=np.linalg.norm(d,axis=1)
    out=np.zeros((len(d),4,4))
    good=r>=.05
    if np.any(good):
        v=d[good]/r[good,None]; ss,ps,spv,pi,sg=sp(r[good]).T
        # S_sp = radial integral times direction; S_pp is isotropic transverse + longitudinal.
        out[good,0,0]=ss; out[good,0,1:]=ps[:,None]*v; out[good,1:,0]=spv[:,None]*v
        out[good,1:,1:]=pi[:,None,None]*np.eye(3)+(sg-pi)[:,None,None]*v[:,:,None]*v[:,None,:]
    for k in np.flatnonzero(~good):
        out[k]=overlap_block(BASIS,BASIS,d[k].copy(),QUAD)
    return out
def validate_integrals(sp,cutoff):
    rng=np.random.default_rng(123)
    d=rng.normal(size=(48,3)); d*=rng.uniform(.5,cutoff,size=(48,1))/np.linalg.norm(d,axis=1)[:,None]
    expected=np.array([overlap_block(BASIS,BASIS,x.copy(),QUAD) for x in d])
    diff=np.max(np.abs(blocks_rotated(d,sp)-expected))
    print("MAX_OVERLAP_ERROR",diff,flush=True)
    assert diff<2e-8, diff
def prepare(atoms,cutoff,sp):
    i,j,t,d=neighbor_list("ijSD",atoms,cutoff,self_interaction=True)
    keep=i>=j
    i,j,t,d=i[keep],j[keep],t[keep,2],d[keep]
    parts=[]
    for shift in np.unique(t):
        pick=t==shift
        parts.append((int(shift),i[pick].astype(np.int32),j[pick].astype(np.int32),blocks_rotated(d[pick],sp)))
    return parts
def eig_at_k(parts,n,k):
    S=np.zeros((4*n,4*n),dtype=np.complex128,order="F")
    for shift,i,j,block in parts:
        phase=np.exp(2j*np.pi*k*shift)
        for a in range(4):
            for b in range(4):
                S[4*i+a,4*j+b]+=phase*block[:,a,b]
    # Only the lower triangle is read by LAPACK. Diagonal is real.
    idx=np.arange(4*n)
    S[idx,idx]=S[idx,idx].real
    H=S.copy(order="F")
    for a in range(4):
        for b in range(4):
            H[a::4,b::4]*=F4[a,b]
    H[idx,idx]=np.tile(EPS,n)*(1-K+K*S[idx,idx].real)
    w,_,info=HEGVD(H,S,jobz="N",uplo="L",overwrite_a=1,overwrite_b=1)
    if info>4*n: raise ValueError(f"Overlap not positive definite at k={k:g}, leading minor={info-4*n}")
    if info: raise ValueError(f"LAPACK zhegvd info={info} at k={k:g}")
    if not np.isfinite(w).all(): raise ValueError("Nonfinite EHT spectrum")
    return w
def spectrum(atoms,cutoff,sp,nk):
    # Midpoint mesh; k and -k have identical eigenvalues without spin/SOC.
    parts=prepare(atoms,cutoff,sp)
    return np.array([eig_at_k(parts,len(atoms),(j+.5)/nk) for j in range(nk//2)])
def features(atoms,cutoff,sp,nk):
    n=len(atoms); E=spectrum(atoms,cutoff,sp,nk)
    electrons=4*n; weights=np.ones(len(E))
    occ,fermi=weighted_occupations(E,weights,electrons)
    assert abs(occ.sum()/len(E)-electrons)<1e-5
    energy=float(np.sum(E*occ)/len(E))
    v=E[:,electrons//2-1]; c=E[:,electrons//2]
    indirect=float(c.min()-v.max())
    sig=.15
    dos=float(2*np.exp(-.5*((E-fermi)/sig)**2).sum()/len(E)/n/sig/np.sqrt(2*np.pi))
    return dict(status="OK",error="",electronic_energy_eV=energy,electronic_energy_per_atom_eV=energy/n,
        fermi_eV=fermi,sampled_gap_eV=max(0.,indirect),sampled_indirect_gap_signed_eV=indirect,
        sampled_direct_gap_eV=float(np.min(c-v)),vbm_fixed_band_eV=float(v.max()),cbm_fixed_band_eV=float(c.min()),
        dos_at_fermi_states_eV_atom=dos,occupied_bandwidth_eV=float(fermi-E.min()),
        orbitals=4*n,electrons=electrons,nkpoints=nk,cutoff_A=cutoff)
def load(row,r,a):
    pre=f"R{r}_{a}"; turns=float(row[pre+"_turns"])
    p=ROOT/Path(row["CIF"]).stem/f"{a}_R{r}_N{turns:g}"/"scroll.xyz"
    at=read(p)
    if list(at.pbc)!=[False,False,True] or len(at)!=int(row[pre+"_natoms"]) or set(at.get_chemical_symbols())!={"C"}:
        raise ValueError(f"Invalid input: {p}")
    if not np.isfinite(at.positions).all(): raise ValueError("Nonfinite positions")
    at.wrap()
    return at
def validate(rows,sp,args):
    validate_integrals(sp,args.cutoff)
    # A fragment of an actual scroll, maintaining original axial PBC.
    a=load(rows[0],4,"a")
    a=a[:8]
    s=from_ase_atoms(a,"scroll-test",cutoff=args.cutoff,parameter_table=PARAM_TABLE)
    s.weighted=False; s.k_constant=K
    s.kpoints=build_kmesh((4,),1,shift=(.5,))
    ref=periodic(s,quadrature=QUAD,workers=1,cutoff=args.cutoff,bands=True,compute_dos=False)
    fast=spectrum(a,args.cutoff,sp,4)
    np.testing.assert_allclose(fast,ref["band_energies_eV"][:2],atol=3e-6,rtol=1e-7)
    x=features(a,args.cutoff,sp,4)
    e=ref["sampled_properties"]["average_electronic_energy_eV"]
    np.testing.assert_allclose(x["electronic_energy_eV"],e,atol=1e-5,rtol=1e-7)
    print("VALIDATED_UPSTREAM",e,x["electronic_energy_eV"],"max eigenvalue error",abs(fast-ref["band_energies_eV"][:2]).max(),flush=True)
    from ase.build import nanotube
    for n,m in [(5,5),(9,0),(10,0),(12,0)]:
        at=nanotube(n,m,bond=1.44,vacuum=8); at.pbc=[False,False,True]
        v=features(at,args.cutoff,sp,120)
        print("CNT_BENCHMARK",n,m,v["sampled_gap_eV"],flush=True)
    for row,r,ax in [(rows[0],4,"a")]:
        at=load(row,r,ax); start=time.monotonic(); v=features(at,args.cutoff,sp,args.nk)
        print("REAL_TEST",row["CIF"],r,ax,len(at),json.dumps(v),"seconds",time.monotonic()-start,flush=True)
def export(db,rows):
    base=ROOT/"manifest_RACE.csv"; out=ROOT/"manifest_huckell.csv"; tmp=out.with_suffix(".csv.tmp")
    headers=[f"R{r}_{a}_huckell_{k}" for r,a in CONFIGS for k in FIELDS]
    count=0
    with base.open(newline="") as f,tmp.open("w",newline="") as g:
        reader=csv.reader(f); writer=csv.writer(g); h=next(reader); writer.writerow(h+headers)
        for row,old in zip(rows,reader,strict=True):
            if old[0]!=row["CIF"]: raise ValueError("RACE manifest order mismatch")
            vals=[]
            for r,a in CONFIGS:
                x=db.execute("SELECT payload FROM results WHERE cif=? AND config=?",(row["CIF"],f"R{r}_{a}")).fetchone()
                if x is None: break
                result=json.loads(x[0]); vals.extend(result.get(k) for k in FIELDS)
            if len(vals)!=len(headers): break
            writer.writerow(old+vals); count+=1
    tmp.replace(out)
    print(f"EXPORTED {count}/{len(rows)} rows {len(h)+len(headers)} columns -> {out}",flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--nk",type=int,default=8);p.add_argument("--cutoff",type=float,default=9.)
    p.add_argument("--test",action="store_true");p.add_argument("--export-only",action="store_true");p.add_argument("--retry-errors",action="store_true")
    args=p.parse_args()
    if args.nk<2 or args.nk%2 or args.cutoff<=.1: p.error("nk must be positive even >=2; cutoff >0.1")
    with (ROOT/"manifest.csv").open() as f: rows=list(csv.DictReader(f))
    if len(rows)!=len({row["CIF"] for row in rows}): raise ValueError("Duplicate CIF names")
    meta={"script_sha256":hashfile(Path(__file__)),"repo_commit":subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip(),
          "parameter_sha256":hashfile(REPO/"pyaehmop/eht_parms.dat"),"manifest_sha256":hashfile(ROOT/"manifest.csv"),"race_sha256":hashfile(ROOT/"manifest_RACE.csv"),
          "nk":args.nk,"cutoff_A":args.cutoff,"quadrature":QUAD,"pbc":[False,False,True],"kmesh":"uniform midpoint, time reversal symmetry",
          "spin":"spin-degenerate, no SOC","energy":"occupied EHT eigenvalue sum, k-weighted; not DFT total energy",
          "basis":"Kienle Cerda Ghosh 2006 Table I C-sp, normalized DZ 2p","coupling":"unweighted Wolfsberg-Helmholtz K=2.8","parameter_source":"10.1063/1.2259818","onsite_eV":[-20.316,-13.670],"zeta_s":[2.037],"zeta_p":[1.777,3.249],"p_coefficients":[0.640,0.412],"overlap":"cubic spline 0.005 A radial integrals from upstream; exact rotation","dos_sigma_eV":.15,
          "versions":{k:version(k) for k in ("numpy","scipy","ase")}}
    meta=json.loads(json.dumps(meta))
    if args.test: validate(rows,spline_table(args.cutoff),args); return
    db=sqlite3.connect(ROOT/"huckell_checkpoint.sqlite");db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS meta (id INTEGER PRIMARY KEY,payload TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS results (cif TEXT,config TEXT,payload TEXT,PRIMARY KEY(cif,config))")
    old=db.execute("SELECT payload FROM meta WHERE id=1").fetchone()
    if old and json.loads(old[0])!=meta: raise ValueError("Checkpoint metadata mismatch")
    if not old: db.execute("INSERT INTO meta VALUES(1,?)",(json.dumps(meta),));db.commit()
    (ROOT/"manifest_huckell_metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    if args.export_only: export(db,rows);return
    sp=spline_table(args.cutoff);validate_integrals(sp,args.cutoff)
    done=db.execute("SELECT COUNT(*) FROM results").fetchone()[0];total=len(rows)*len(CONFIGS);start=time.monotonic()
    print(f"RESUME {done}/{total}",flush=True)
    for ri,row in enumerate(rows,1):
        for r,a in CONFIGS:
            config=f"R{r}_{a}"
            old=db.execute("SELECT payload FROM results WHERE cif=? AND config=?",(row["CIF"],config)).fetchone()
            if old and not(args.retry_errors and json.loads(old[0])["status"]!="OK"): continue
            try:
                result=features(load(row,r,a),args.cutoff,sp,args.nk)
                json.dumps(result,allow_nan=False)
            except Exception as exc:
                traceback.print_exc();result={"status":"ERROR","error":str(exc)}
            db.execute("INSERT OR REPLACE INTO results VALUES(?,?,?)",(row["CIF"],config,json.dumps(result,allow_nan=False)));db.commit()
            done+=not bool(old)
            print(f"{done}/{total} {row['CIF']} {config} {result['status']} E/N={result.get('electronic_energy_per_atom_eV')} elapsed={time.monotonic()-start:.1f}",flush=True)
        if ri==1 or ri%25==0: export(db,rows)
    export(db,rows);print("COMPLETE; inspect status columns",flush=True)
if __name__=="__main__": main()

