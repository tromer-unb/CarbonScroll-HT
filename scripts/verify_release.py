#!/usr/bin/env python3
"""Verify frozen release data without executing any scientific calculation."""
import csv, hashlib, json, zipfile, collections
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()
def rows(p):
 with (ROOT/p).open() as f:return list(csv.DictReader(f))
def main():
 d=rows('data/manifest_R6_paired_k256.csv');w=rows('data/manifest_R6_wide_k256.csv')
 assert len(d)==2464 and len(w)==1232 and len(d[0])==638
 ids=[int(r['id']) for r in d];assert len(set(ids))==2464
 groups=collections.defaultdict(set)
 for r in d:groups[r['CIF']].add(r['axis'])
 assert len(groups)==1232 and all(v=={'a','b'} for v in groups.values())
 assert sum(k.startswith(('race_rdf_','race_adf_','race_joint_')) for k in d[0])==576
 idx=rows('data/structures_index.csv');assert len(idx)==2466
 assert len(rows('data/excluded_configurations.csv'))==2
 for name,n in [('structures/2D/parent_cifs_1234.zip',1234),('structures/scrolls/initial_xyz_2468.zip',2468),('structures/scrolls/relaxed_xyz_2466.zip',2466),('structures/scrolls/relaxed_cifs_2466.zip',2466),('structures/scrolls/per_structure_results.zip',7398),('data/electronic_dense/all_result_records.zip',2464)]:
  with zipfile.ZipFile(ROOT/name) as z:
   assert len(z.namelist())==n and z.testzip() is None,name
  print('Archive verified:',name,n)
 for r in idx:
  assert sha(ROOT/r['relaxed_xyz'])==r['relaxed_xyz_sha256'],r['id']
  assert sha(ROOT/'data'/r['relaxed_cif'])==r['cif_sha256'],r['id']
 selected={694,695,1582,1583,1970,1971}
 for r in d:
  assert r['mace_status']=='CONVERGED' and r['huckell_k256_status']=='OK'
  assert float(r['mace_fmax_eV_A'])<=0.05
  assert sha(ROOT/r['initial'])==r['initial_sha256']
  assert sha(ROOT/'data/CIFs_parent'/r['CIF'])==r['CIF_sha256']
  p=ROOT/'data'/r['huckell_k256_spectrum_file'];meta=json.loads((p.parent/'result.json').read_text())
  assert meta['status']=='OK' and meta['spectrum_sha256']==r['huckell_k256_spectrum_sha256'] and meta['geometry_sha256']==r['relaxed_sha256']
  if int(r['id']) in selected:assert sha(p)==r['huckell_k256_spectrum_sha256']
 for sig in ['050','150']:
  with np.load(ROOT/f'data/electronic_dense/dos_sigma{sig}_all.npz',allow_pickle=False) as z:
   assert list(z['id'])==ids
   assert z['dos_states_eV_atom'].shape==(2464,1001)
   assert np.isfinite(z['dos_states_eV_atom']).all()
   assert np.allclose(z['energy_minus_fermi_eV'],np.linspace(-5,5,1001))
   for i in selected:
    with np.load(ROOT/f'data/electronic_dense/systems/{i}/spectrum.npz',allow_pickle=False) as raw:
     assert np.array_equal(z['dos_states_eV_atom'][ids.index(i)],raw[f'dos_sigma{sig}_states_eV_atom'])
 for p in (ROOT/'figures').glob('*.png'):
  with Image.open(p) as im:assert min(im.info['dpi'])>599,p
 for spin in ['AF','FM']:
  p=ROOT/f'data/DFT_graphene_siesta/{spin}/k24'
  assert (p/'0_NORMAL_EXIT').is_file() and (p/'scroll.bands').is_file() and (p/'scroll.out').is_file()
  assert sha(p/'C.psf')=='ad5e3a6652a9c10e416a1abcd25d63ce8527d2fb758f6dbc729e00bd18f4ec22'
 print('PASS: paired manifests, coordinate SHA256, 2464 dense records, 2 full DOS arrays, selected spectra, DFT inputs and figure resolution.')
if __name__=='__main__':main()
