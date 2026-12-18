#!/usr/bin/env python3
"""Lightweight export of the verified orthorhombic R6 geometries to P1 CIF."""
import csv,json,math,hashlib,shutil,re,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
R=Path(__file__).resolve().parents[1];S=R.parent;RES=R/'results'
OUT=RES/'curated';TMP=RES/'curated.building'
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):return digest(p.read_bytes())
def load(p):return json.loads(p.read_text())
def read_csv(p):
    with p.open() as f:return list(csv.DictReader(f))
def write_csv(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    assert not OUT.exists() and not TMP.exists()
    good=read_csv(RES/'manifest_R6_clean.csv');paired=read_csv(RES/'manifest_R6_wide_clean.csv')
    raw=read_csv(RES/'manifest_R6.csv')
    assert len(good)==2466 and len(paired)==1232
    paired_names={r['CIF'] for r in paired}
    assert len(paired_names)==1232
    assert len({(r['CIF'],r['axis']) for r in good})==2466
    TMP.mkdir();(TMP/'CIFs_parent').mkdir();(TMP/'CIFs_relaxed').mkdir()
    for filename,clean in [('manifest_R6.csv','manifest_R6_clean.csv'),('manifest_R6_wide.csv','manifest_R6_wide_clean.csv'),('manifest_R6_paired.csv','manifest_R6_paired_clean.csv')]:
        shutil.copy2(RES/clean,TMP/filename)
    bad=[r for r in raw if not(r['mace_status']=='CONVERGED' and r['race_status']==r['huckell_status']=='OK')]
    assert len(bad)==2
    write_csv(TMP/'excluded_configurations.csv',[{k:r[k] for k in ['id','CIF','axis','natoms','mace_status','mace_fmax_eV_A','race_status','huckell_status']}|{'reason':'Final force above 0.05 eV/A'} for r in bad])
    hashes={r['CIF']:r['CIF_sha256'] for r in good}
    def copy_parent(name):
        b=(S/'CIFs'/name).read_bytes();assert digest(b)==hashes[name],name
        (TMP/'CIFs_parent'/name).write_bytes(b)
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i,_ in enumerate(ex.map(copy_parent,sorted(paired_names)),1):
            if i%200==0:print('PARENT',i,flush=True)
    print('PARENT_COMPLETE',len(paired_names),flush=True)
    def export(r):
        d=(S/r['initial']).parent/'mace_d3';xyz=d/'relaxed.xyz'
        data=xyz.read_bytes();h=digest(data)
        m=load(d/'result.json');rr=load(d/'race.json');hh=load(d/'huckell.json')
        assert h==r['relaxed_sha256']==m['relaxed_sha256']==rr['geometry_sha256']==hh['geometry_sha256'],r['id']
        assert m['status']=='CONVERGED' and rr['status']==hh['status']=='OK' and float(m['fmax_eV_A'])<=.05
        assert str(m['id'])==r['id'] and m['CIF']==r['CIF'] and m['axis']==r['axis']
        assert float(m['fmax_eV_A'])==float(r['mace_fmax_eV_A'])
        lines=data.decode().splitlines();n=int(lines[0]);assert n==int(r['natoms']) and len(lines)==n+2
        header=lines[1];assert 'pbc="F F T"' in header and 'Properties=species:S:1:pos:R:3' in header
        cell=list(map(float,re.search(r'Lattice="([^"]+)"',header).group(1).split()))
        assert len(cell)==9 and all(cell[i]==0 for i in (1,2,3,5,6,7)) and all(math.isfinite(cell[i]) and cell[i]>0 for i in (0,4,8)),r['id']
        L=[cell[0],cell[4],cell[8]]
        name=Path(r['CIF']).stem+'_'+r['axis']+'_R6_N2.cif'
        dest=TMP/'CIFs_relaxed'/name
        out=['data_scroll_'+r['id'],'# Physical periodicity: F F T (along c).',"_symmetry_space_group_name_H-M 'P 1'",'_symmetry_Int_Tables_number 1']
        out += [f'_cell_length_{k} {v:.14f}' for k,v in zip('abc',L)]
        out += ['_cell_angle_alpha 90','_cell_angle_beta 90','_cell_angle_gamma 90','loop_','_symmetry_equiv_pos_as_xyz',"'x,y,z'",'loop_','_atom_site_label','_atom_site_type_symbol','_atom_site_fract_x','_atom_site_fract_y','_atom_site_fract_z','_atom_site_occupancy']
        start=len(out);positions=[]
        for i,line in enumerate(lines[2:],1):
            fields=line.split();assert len(fields)==4 and fields[0]=='C'
            xyzv=list(map(float,fields[1:]));assert all(math.isfinite(v) for v in xyzv)
            positions.append(xyzv)
            f=[v/l for v,l in zip(xyzv,L)]
            out.append(f'C{i} C '+ ' '.join(f'{v:.14f}' for v in f)+' 1.0')
        dest.write_text('\n'.join(out)+'\n')
        # Parse exported fractional-coordinate records and compare Cartesian coordinates.
        check=dest.read_text().splitlines();assert len(check)==start+n and check[:start]==out[:start]
        L_out=[float(check[k].split()[1]) for k in range(4,7)]
        err=0.
        for v,line in zip(positions,check[start:]):
            f=line.split();assert len(f)==6 and f[1]=='C'
            q=[float(x)*l for x,l in zip(f[2:5],L_out)]
            err=max(err,math.sqrt(sum((x-y)**2 for x,y in zip(v,q))))
        assert err<1e-7,(r['id'],err)
        return dict(id=r['id'],CIF=r['CIF'],axis=r['axis'],natoms=n,relaxed_cif='CIFs_relaxed/'+name,relaxed_xyz=str(xyz.relative_to(S)),relaxed_xyz_sha256=h,cif_sha256=sha(dest),paired_material=r['CIF'] in paired_names,initial_status=r['initial_status'],pbc='F F T',cif_roundtrip_max_displacement_A=err)
    index=[]
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i,r in enumerate(ex.map(export,good),1):
            index.append(r)
            if i%100==0:print('RELAXED',i,len(good),flush=True)
    assert len(set(r['relaxed_cif'] for r in index))==len(index)==len(list((TMP/'CIFs_relaxed').glob('*.cif')))==2466
    assert len(list((TMP/'CIFs_parent').glob('*.cif')))==1232
    write_csv(TMP/'structures_index.csv',index)
    meta=dict(configurations_valid=2466,configurations_excluded=2,materials_paired=1232,paired_configurations=2464,parent_CIFs=1232,relaxed_CIFs=2466,initial_CHECK_retained=sum(r['initial_status']=='CHECK' for r in good),max_cif_cartesian_roundtrip_A=max(r['cif_roundtrip_max_displacement_A'] for r in index),filter='MACE CONVERGED (Fmax <= 0.05 eV/A), RACE OK, HUCKEL OK',source_manifest_sha256=sha(RES/'manifest_R6.csv'),pbc=[False,False,True])
    (TMP/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    (TMP/'README.txt').write_text("""Curated R6 dataset.
manifest_R6.csv: 2466 individually valid configurations.
manifest_R6_wide.csv: 1232 materials with both axes valid.
manifest_R6_paired.csv: 2464 configurations belonging to the paired materials.
CIFs_relaxed: 2466 relaxed nanoscrolls in P1, retaining final cell and coordinates.
CIFs_parent: 1232 original planar CIFs, only complete paired materials.
structures_index.csv maps individual configurations to CIFs and geometry hashes.
Excluded rows recorded separately for audit. Successful recoveries and six initial CHECK flags with converged final results retained.
CIF readers typically assume 3D periodicity; restore PBC (False, False, True) before calculations or use original relaxed.xyz.
Raw files remain unchanged.
""")
    TMP.rename(OUT);print('COMPLETE',json.dumps(meta),flush=True)
if __name__=='__main__':main()

