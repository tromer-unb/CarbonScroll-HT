#!/usr/bin/env python3
"""RACE on nanoscrolls, in manifest order; uses upstream RACE aggregation.
Run from any directory. Outputs are separate from the original manifest.
"""
import os
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import argparse, csv, hashlib, json, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np
from ase.io import read
from ase.neighborlist import NeighborList, NewPrimitiveNeighborList
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE/"RACE"/"src"))
import RACE_descriptor as race
ORIGINAL_LOCAL = race.compute_local_environment
ORIGINAL_NL = race.NeighborList
RADII = (4,6,8,10,12,14)
AXES = ("a","b")
CONFIGS = [(r,a) for r in RADII for a in AXES]
NAMES = ([f"rdf_{s}_{k:02d}" for k in range(race.N_R) for s in ("mean","std")]
         + [f"adf_{s}_{k:02d}" for k in range(race.N_A) for s in ("mean","std")]
         + [f"joint_{s}_{k:04d}" for k in range(race.N_R*race.N_A) for s in ("mean","std")]
         + ["n_atoms","z_mean","z_std","z_min","z_max"])

def local_vectorized(atoms,i,Z,nl,r_centers,a_centers,sigma_a):
    idx, off = nl.get_neighbors(i)
    vec = atoms.positions[idx] + off @ np.asarray(atoms.cell) - atoms.positions[i]
    r = np.linalg.norm(vec,axis=1)
    good = (r >= race.EPS) & (r < race.R_CUT)
    r, vec, idx = r[good], vec[good], idx[good]
    w = 0.5*(np.cos(np.pi*r/race.R_CUT)+1.0)*np.sqrt(Z[i]*Z[idx])
    kr = np.exp(-0.5*((r[:,None]-r_centers)/race.SIGMA_R)**2)
    rdf = w @ kr
    adf = np.zeros(race.N_A)
    joint = np.zeros((race.N_R,race.N_A))
    if len(r) >= 2:
        p,q = np.triu_indices(len(r),1)
        cos = np.einsum("ij,ij->i",vec[p],vec[q])/(r[p]*r[q])
        theta = np.arccos(np.clip(cos,-1,1))
        ka = np.exp(-0.5*((theta[:,None]-a_centers)/sigma_a)**2)
        weighted = (w[p]*w[q])[:,None]*ka
        adf = weighted.sum(axis=0)
        joint = (kr[p]+kr[q]).T @ weighted
    if race.NORMALIZE_LOCAL:
        rdf,adf,joint = map(race.safe_l1_normalize,(rdf,adf,joint))
    return rdf,adf,joint

def fast_nl(*args,**kwargs):
    return NeighborList(*args, primitive=NewPrimitiveNeighborList, **kwargs)

def init_worker(fast):
    race.compute_local_environment = local_vectorized if fast else ORIGINAL_LOCAL
    race.NeighborList = fast_nl if fast else ORIGINAL_NL

def load_atoms(path,expected):
    atoms=read(path,format="vasp")
    atoms.pbc=(False,False,True)
    if len(atoms)!=expected or len(atoms)==0:
        raise ValueError(f"{path}: expected {expected} atoms, found {len(atoms)}")
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell).all():
        raise ValueError(f"{path}: nonfinite geometry")
    if set(atoms.get_chemical_symbols()) != {"C"}:
        raise ValueError(f"{path}: not pure carbon")
    return atoms

def files_for(root,row):
    stem=Path(row["CIF"]).stem
    for r,a in CONFIGS:
        prefix=f"R{r}_{a}"
        turns=float(row[prefix+"_turns"])
        p=root/stem/f"{a}_R{r}_N{turns:g}"/"POSCAR"
        if not p.is_file():
            raise FileNotFoundError(p)
        yield prefix,p,int(row[prefix+"_natoms"])

def calculate(row,root):
    result=[row["CIF"]]
    for prefix,p,expected in files_for(root,row):
        try:
            feats=race.compute_descriptor(load_atoms(p,expected))
            values=np.asarray([feats[k] for k in NAMES],dtype=float)
            if not np.isfinite(values).all():
                raise ValueError("nonfinite descriptor")
            result.extend(format(v,".17g") for v in values)
        except Exception as exc:
            raise RuntimeError(f"{row['CIF']} {prefix}: {exc}") from exc
    return result

def validate(root,rows):
    tests=[list(files_for(root,rows[0]))[0],list(files_for(root,rows[-1]))[-1]]
    for prefix,p,n in tests:
        atoms=load_atoms(p,n)
        init_worker(False); start=time.monotonic()
        ref=race.compute_descriptor(atoms); slow=time.monotonic()-start
        init_worker(True); start=time.monotonic()
        got=race.compute_descriptor(atoms); fast=time.monotonic()-start
        a=np.array([ref[k] for k in NAMES]); b=np.array([got[k] for k in NAMES])
        np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-11)
        print(f"VALIDATED {p.parent.parent.name}/{prefix} n={n} max_abs={abs(a-b).max():.3g} original={slow:.3f}s vectorized={fast:.3f}s",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=BASE/"scrolls")
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--validate-only",action="store_true")
    p.add_argument("--original",action="store_true")
    args=p.parse_args()
    root=args.root.resolve()
    manifest=root/"manifest.csv"
    with manifest.open(newline="") as f:
        reader=csv.DictReader(f); original_columns=reader.fieldnames; rows=list(reader)
    if not rows or len({x["CIF"] for x in rows})!=len(rows):
        raise ValueError("Empty manifest or duplicate CIF names")
    if len({Path(x["CIF"]).stem for x in rows})!=len(rows):
        raise ValueError("Duplicate CIF stems")
    count=sum(1 for row in rows for _ in files_for(root,row))
    print(f"Manifest {len(rows)} rows, {count} POSCAR paths validated",flush=True)
    if args.validate_only:
        validate(root,rows); return
    header=["CIF"]+[f"R{r}_{a}_{k}" for r,a in CONFIGS for k in NAMES]
    out=root/"descriptor_RACE.csv"
    meta=root/"descriptor_RACE_metadata.json"
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    metadata={"manifest_sha256":sha(manifest),"RACE_source_sha256":sha(Path(race.__file__)),
              "wrapper_sha256":sha(Path(__file__)), "pbc":[False,False,True],
              "input":"POSCAR","vectorized":not args.original,"radii":RADII,"axes":AXES,
              "parameters":{k:getattr(race,k) for k in ("R_CUT","R_MIN","N_R","N_A","SIGMA_R","SIGMA_A_DEG","NORMALIZE_LOCAL","NORMALIZE_GLOBAL","EPS")},
              "expected_rows":len(rows),"features_per_scroll":len(NAMES)}
    metadata=json.loads(json.dumps(metadata))
    done=0
    if out.exists():
        if not meta.exists() or json.loads(meta.read_text())!=metadata:
            raise ValueError("Existing CSV metadata mismatch; move existing outputs before restarting")
        # Read completed rows in order; truncate only an interrupted final line.
        with out.open("rb+") as f:
            line=f.readline()
            if next(csv.reader([line.decode()]))!=header: raise ValueError("CSV header mismatch")
            while True:
                pos=f.tell(); line=f.readline()
                if not line: break
                if not line.endswith(b"\n"):
                    f.seek(pos); f.truncate(); break
                vals=next(csv.reader([line.decode()]))
                if done>=len(rows) or len(vals)!=len(header) or vals[0]!=rows[done]["CIF"]:
                    raise ValueError(f"Invalid existing CSV row {done+1}")
                done+=1
    else:
        meta.write_text(json.dumps(metadata,indent=2)+"\n")
        with out.open("x",newline="") as f: csv.writer(f).writerow(header)
    print(f"Resuming from {done}/{len(rows)}; {args.workers} workers; {len(header)} columns",flush=True)
    start=time.monotonic()
    with out.open("a",newline="") as f, ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker,initargs=(not args.original,)) as pool:
        writer=csv.writer(f)
        for i,vals in enumerate(pool.map(partial(calculate,root=root),rows[done:],chunksize=1),done+1):
            writer.writerow(vals); f.flush()
            print(f"{i}/{len(rows)} {vals[0]} elapsed={time.monotonic()-start:.1f}s",flush=True)
    combined=root/"manifest_RACE.csv"
    temp=combined.with_suffix(".csv.tmp")
    with out.open(newline="") as f, temp.open("w",newline="") as g:
        reader=csv.reader(f); writer=csv.writer(g); next(reader)
        writer.writerow(original_columns+header[1:])
        for row,vals in zip(rows,reader,strict=True):
            if vals[0]!=row["CIF"]: raise ValueError("Order mismatch")
            writer.writerow([row[k] for k in original_columns]+vals[1:])
    temp.replace(combined)
    print(f"COMPLETE: {out} and {combined}",flush=True)
if __name__=="__main__":
    main()

