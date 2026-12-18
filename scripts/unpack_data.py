#!/usr/bin/env python3
"""Extract frozen release archives safely, without replacing modified files."""
from pathlib import Path
import csv, argparse, zipfile, shutil
ROOT=Path(__file__).resolve().parents[1]
ARCHIVES=[
 'structures/2D/parent_cifs_1234.zip',
 'structures/scrolls/relaxed_cifs_2466.zip',
 'structures/scrolls/initial_xyz_2468.zip',
 'structures/scrolls/relaxed_xyz_2466.zip',
 'structures/scrolls/per_structure_results.zip',
 'data/electronic_dense/all_result_records.zip',
]
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--force',action='store_true',help='explicitly replace existing extracted files')
 a=p.parse_args()
 for rel in ARCHIVES:
  with zipfile.ZipFile(ROOT/rel) as z:
   for info in z.infolist():
    if info.is_dir(): continue
    target=(ROOT/info.filename).resolve()
    if ROOT not in target.parents: raise ValueError('Unsafe archive member: '+info.filename)
    if target.exists() and not a.force: continue
    target.parent.mkdir(parents=True,exist_ok=True)
    with z.open(info) as src,target.open('wb') as dst: shutil.copyfileobj(src,dst)
  print('Ready:',rel)
 with (ROOT/'data/manifest_R6_paired_k256.csv').open() as f:
  names=sorted({r['CIF'] for r in csv.DictReader(f)})
 parent=ROOT/'data/CIFs_parent';parent.mkdir(exist_ok=True)
 for n in names:
  dst=parent/n
  if not dst.exists() or a.force: shutil.copy2(ROOT/'data/CIFs_all_original'/n,dst)
 print('Ready:',len(names),'paired input parent CIFs')
if __name__=='__main__':main()
