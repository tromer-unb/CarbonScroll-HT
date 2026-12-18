#!/usr/bin/env python3
"""Create a curated, provenance-checked dataset; raw files stay unchanged."""
import csv,json,hashlib,math,shutil,time,os
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from ase.io import read
from ase.geometry import cellpar_to_cell
R=Path(__file__).resolve().parents[1]
S=R.parent;RES=R/'results';OUT=RES/'clean';TMP=RES/'clean.building'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def write_csv(p,header,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=header);w.writeheader();w.writerows(rows)
def main():
    assert not OUT.exists() and not TMP.exists(), 'Output already exists; no overwrite'
    with (RES/'manifest_R6.csv').open() as f:
        rd=csv.DictReader(f);head=rd.fieldnames;rows=list(rd)
    with (RES/'manifest_R6_wide.csv').open() as f:
        rd=csv.DictReader(f);widehead=rd.fieldnames;wide=list(rd)
    assert len(rows)==2468 and len({r['id'] for r in rows})==2468 and len(wide)==1234
    good=[r for r in rows if r['mace_status']=='CONVERGED' and r['race_status']==r['huckell_status']=='OK']
    bad=[r for r in rows if r not in good] # only two exclusions
    assert len(good)==2466 and len(bad)==2
    grouped=defaultdict(set)
    for r in good:grouped[r['CIF']].add(r['axis'])
    paired={c for c,a in grouped.items() if a=={'a','b'}}
    assert len(paired)==1232
    TMP.mkdir()
    for sub in ('CIFs_relaxed','CIFs_parent'): (TMP/sub).mkdir()
    # Dataset with all valid configurations; separate paired-only dataset.
    write_csv(TMP/'manifest_R6.csv',head,good)
    write_csv(TMP/'manifest_R6_wide.csv',widehead,[r for r in wide if r['CIF'] in paired])
    write_csv(TMP/'manifest_R6_paired.csv',head,[r for r in good if r['CIF'] in paired])
    write_csv(TMP/'excluded_configurations.csv',['id','CIF','axis','natoms','initial_status','mace_status','mace_fmax_eV_A','race_status','huckell_status','reason'],[dict({k:r[k] for k in ['id','CIF','axis','natoms','initial_status','mace_status','mace_fmax_eV_A','race_status','huckell_status']},reason='Final MACE residual force above 0.05 eV/Angstrom') for r in bad])
    print('FILTERED',len(good),'paired materials',len(paired),flush=True)
    # Read full-precision extxyz; write P1 CIF without changing relaxed geometry.
    def export(r):
        d=(S/r['initial']).parent/'mace_d3';xyz=d/'relaxed.xyz'
        m=load(d/'result.json');race=load(d/'race.json');huck=load(d/'huckell.json')
        digest=sha(xyz)
        assert digest==r['relaxed_sha256']==m['relaxed_sha256']==race['geometry_sha256']==huck['geometry_sha256'],r['id']
        assert m['status']=='CONVERGED' and race['status']==huck['status']=='OK',r['id']
        assert m['id']==r['id'] and m['CIF']==r['CIF'] and m['axis']==r['axis'] and float(m['fmax_eV_A'])<=.05
        assert math.isclose(float(r['mace_fmax_eV_A']),float(m['fmax_eV_A']),rel_tol=1e-12)
        for k in head[16:]:
            if k=='huckell_status' or k=='huckell_error':continue
            assert r[k] and math.isfinite(float(r[k])),(r['id'],k)
        a=read(xyz)
        assert len(a)==int(r['natoms']) and set(a.numbers)=={6} and list(a.pbc)==[False,False,True]
        assert np.isfinite(a.positions).all() and np.isfinite(a.cell).all()
        cp=a.cell.cellpar();cell=np.asarray(a.cell)
        # CIF standard cell orientation must be equivalent to saved orthogonal cell.
        assert np.allclose(cell,cellpar_to_cell(cp),rtol=0,atol=1e-8),r['id']
        frac=a.get_scaled_positions(wrap=False)
        name=Path(r['CIF']).stem+'_'+r['axis']+'_R6_N2.cif'
        dest=TMP/'CIFs_relaxed'/name
        lines=['data_scroll_'+r['id'],'# Relaxed nanoscroll; physical PBC: F F T (z axis).',
               "_symmetry_space_group_name_H-M 'P 1'",'_symmetry_Int_Tables_number 1']
        for k,v in zip(('length_a','length_b','length_c','angle_alpha','angle_beta','angle_gamma'),cp):
            lines.append(f'_cell_{k} {v:.14f}')
        lines+=['loop_','_symmetry_equiv_pos_as_xyz',"'x,y,z'",'loop_','_atom_site_label','_atom_site_type_symbol','_atom_site_fract_x','_atom_site_fract_y','_atom_site_fract_z','_atom_site_occupancy']
        lines += [f'C{i+1} C {x:.14f} {y:.14f} {z:.14f} 1.0' for i,(x,y,z) in enumerate(frac)]
        dest.write_text('\n'.join(lines)+'\n')
        # Verify every exported CIF's atom count, metric and positions modulo lattice.
        b=read(dest,format='cif')
        assert len(b)==len(a) and set(b.numbers)=={6},r['id']
        assert np.allclose(b.cell,a.cell,rtol=0,atol=1e-8),r['id']
        delta=b.get_scaled_positions(wrap=False)-frac;delta-=np.rint(delta)
        err=float(np.max(np.linalg.norm(delta@cell,axis=1)))
        assert err<1e-7,(r['id'],err)
        return dict(id=r['id'],CIF=r['CIF'],axis=r['axis'],natoms=r['natoms'],relaxed_cif='CIFs_relaxed/'+name,relaxed_xyz=str(xyz.relative_to(S)),relaxed_xyz_sha256=digest,cif_sha256=sha(dest),paired_material=r['CIF'] in paired,initial_status=r['initial_status'],pbc='F F T',cif_roundtrip_max_displacement_A=err)
    index=[]
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i,entry in enumerate(ex.map(export,good),1):
            index.append(entry)
            if i%100==0:print('EXPORTED',i,len(good),flush=True)
    assert len({x['relaxed_cif'] for x in index})==len(good)==len(list((TMP/'CIFs_relaxed').glob('*.cif')))
    write_csv(TMP/'structures_index.csv',list(index[0]),index)
    parent_hash={r['CIF']:r['CIF_sha256'] for r in rows}
    for name in sorted(paired):
        src=S/'CIFs'/name
        assert sha(src)==parent_hash[name],name
        shutil.copy2(src,TMP/'CIFs_parent'/name)
    assert len(list((TMP/'CIFs_parent').glob('*.cif')))==1232
    meta=dict(configurations_total=len(rows),configurations_valid=len(good),configurations_excluded=len(bad),materials_with_both_axes=len(paired),paired_configurations=len(paired)*2,original_parent_cifs=len(paired),relaxed_cifs=len(index),initial_CHECK_retained=sum(x['initial_status']=='CHECK' for x in good),max_cif_roundtrip_displacement_A=max(x['cif_roundtrip_max_displacement_A'] for x in index),raw_manifest_sha256=sha(RES/'manifest_R6.csv'),raw_wide_sha256=sha(RES/'manifest_R6_wide.csv'),filter='CONVERGED MACE <=0.05 eV/A AND RACE OK AND HUCKEL OK; successful recoveries retained',pbc=[False,False,True],notes='CIF standard readers treat cell as 3D periodic. Keep original relaxed.xyz or restore pbc=F F T for calculations.')
    (TMP/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    (TMP/'README.txt').write_text("""CURATED R6 NANOSCROLL DATASET
manifest_R6.csv: 2466 individually valid configurations; 613 original columns.
manifest_R6_wide.csv: 1232 materials with both a and b valid; 1223 original columns.
manifest_R6_paired.csv: 2464 configurations from those 1232 paired materials.
CIFs_relaxed/: 2466 P1 CIFs from the final MACE+D3 relaxed.xyz coordinates, one per valid configuration.
CIFs_parent/: 1232 original parent CIFs, only materials with both axes valid.
structures_index.csv: mapping of original ID to relaxed CIF and source geometry, hashes, PBC, and paired-material flag.
excluded_configurations.csv: the two nonconverged rows (audit only, not training data).
Successful recoveries and initial CHECK flags with successful final results are retained.
The two successful b-axis configurations of partially complete materials remain in individual data only.
CIF normally implies 3D periodicity; these structures are physically 1D periodic along c, with transverse vacuum. Restore pbc=(False,False,True) before simulations, or use original relaxed.xyz.
Raw manifests and source structures remain unchanged for reproducibility.
""")
    TMP.rename(OUT)
    print('COMPLETE',json.dumps(meta),flush=True)
if __name__=='__main__':main()

