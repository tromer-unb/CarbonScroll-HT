# Local reproduction

## Existing result figures

After cloning, install the pinned analysis requirements, unpack and verify. Run bash reproduce_figures.sh. This uses the frozen results, writes figures locally, and does not launch any electronic calculations or ML training. To retrain, use bash reproduce_figures.sh --train (optional). Python 3.12.3 and the actual analysis dependencies are recorded in environment-analysis.txt.

## Simulations and modified structures

The `code/rerun_one.py` entry point runs one structure or a custom file. Input/outputs are separated so the frozen geometries are not overwritten. Run `python code/rerun_one.py --help`. RACE/EHT use the bundled source snapshots. `scripts/replay_batch.py` supports a specific method, number of workers, BLAS threads, selected IDs and automatic skipping of completed results; use --help. Do not oversubscribe memory: large EHT eigenvalue matrices can require substantial RAM. Use one worker for GPU relaxation unless GPUs are explicitly assigned separately.

For alternate radii, turns, pitch or axes, use the geometry generator help:

    python code/generate_nanoscrolls_wide_production.py --help

The generation script writes new geometry files into a separate output directory. Do not use its output to overwrite the frozen inputs.

MACE: install a compatible local environment using requirements-simulation.txt; production versions were ASE 3.28.0, mace-torch 0.3.15, PyTorch 2.5.1+cu121 and dftd3 1.7.0. Run scripts/fetch_mace_model.py to obtain the pinned checkpoint and verify its checksum. Then use rerun_one.py --method relax. The optional portable MACE wrapper has not been used to reproduce every relaxation and different hardware/precision trajectories may differ. It is not necessary for reproducing this data release.

SIESTA: for either AF or FM, copy the scroll.fdf and C.psf from data/DFT_graphene_siesta/<spin>/k24 into a new directory. With a compatible SIESTA executable:

    siesta < scroll.fdf > scroll.out

For MPI or PBS adapt the local scheduler to the installed SIESTA build and environment. The archived input describes basis, XC, mesh cutoff, spin initialization and k points. The included bands and SCF output files came from completed 24-k SCF calculations. Do not run in the frozen directory.

## Reproduction checks

The published frozen dataset was audited by structure and spectral SHA256. A previously performed single-structure replay on ID 694 reproduced all 581 RACE values exactly and matched original EHT eigenvalues within 5.83e-13 eV. Independently installed SHAP matched native TreeSHAP on a 32-row audit. See outputs/replay_comparison.txt and outputs/shap_crosscheck.log.

`scripts/verify_release.py` checks archive contents, counts, paired IDs, coordinate SHA256, result records, selected spectra SHA256 and all DOS IDs/grids. It runs no MACE, EHT, DFT or training calculation.
