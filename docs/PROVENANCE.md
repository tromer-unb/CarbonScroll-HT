# Dataset provenance

## Parent structures

Shi, X.; Li, S.; Li, J.; Ouyang, T.; Zhang, C.; Tang, C.; He, C.; Zhong, J. High-Throughput Screening of Two-Dimensional Planar sp² Carbon Space Associated with a Labeled Quotient Graph. *J. Phys. Chem. Lett.* **2021**, *12*, 11511–11519. https://doi.org/10.1021/acs.jpclett.1c03193.

- Supporting CIF dataset DOI: https://doi.org/10.1021/acs.jpclett.1c03193.s001
- Figshare ID: 17049993; file ID: 31533543; original file: jz1c03193_si_001.zip.
- License: CC BY-NC 4.0.
- Source archive MD5: 4fd9e7bf3fdab000b049d5c99735d614.
- Byte-level audit: 1,234 / 1,234 project input CIFs are identical to their source counterparts. See structures/2D/source_provenance.json.

The published enumeration includes 1,114 newly proposed planar structures and 120 previously reported structures. No scrolls were imported from that article. CarbonScroll-HT generated two scroll geometries per planar parent, maintaining the original CIF basename as the parent ID.

## Curated structures

The construction used the Archimedean mapping of the finite strip perpendicular to the chosen axial lattice vector, including the oblique cell geometry. The generated XYZ structures retain one-dimensional periodicity along z. A and B refer to the parent axial a and b vectors, respectively, not to the rolling direction.

The final release contains 2,468 initial geometries and 2,466 valid individually relaxed geometries, with the two above-force-limit failures identified in the exclusion table. Only 1,232 complete a/b pairs (2,464 scrolls) enter the paired dataset and ML models. The retained two unpaired valid scrolls are explicitly identified in structures_index.csv.

All coordinate and result identities are preserved by stable configuration ID and SHA256. Unpacked source archives remain separate from simulation replay outputs.

## Simulation sources and parameterizations

- MACE-MPA-0 medium model SHA256: 75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638. D3(BJ), PBE, ATM off, fixed axial cell.
- RACE: https://github.com/tromer-unb/RACE ; DOI 10.1021/acs.jctc.6c01111.
- Extended Hückel: https://github.com/tromer-unb/PyYAeHMOP ; standard carbon orbital energies -21.4 eV (2s) and -11.4 eV (2p), Slater exponent 1.625, weighted coupling K=1.75, interaction cutoff 11 Å. Alternative CNT-oriented parameter source is included only as a variant; it did not produce the curated dataset.
- SIESTA: fixed-geometry spin-polarized AF/FM benchmark at completed SCF k=24; the 48-point SCF refinement was not performed. The actual pseudopotential and SIESTA input are provided.
