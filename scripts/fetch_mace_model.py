#!/usr/bin/env python3
"""Retrieve official MACE-MPA-0 medium checkpoint only on request."""
import hashlib,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; P=ROOT/'models/macempa0mediummodel'
HASH='75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638'
URL='https://github.com/ACEsuit/mace-mp/releases/download/mace_mpa_0/mace-mpa-0-medium.model'
def main():
 P.parent.mkdir(exist_ok=True)
 if P.exists():
  if hashlib.sha256(P.read_bytes()).hexdigest()!=HASH:raise SystemExit('Existing checkpoint has wrong hash; not overwritten.')
  print('Verified existing checkpoint:',P);return
 temp=P.with_suffix('.download')
 urllib.request.urlretrieve(URL,temp)
 if hashlib.sha256(temp.read_bytes()).hexdigest()!=HASH:
  temp.unlink();raise SystemExit('Checkpoint hash mismatch.')
 temp.replace(P);print('Downloaded and verified',P)
if __name__=='__main__':main()
