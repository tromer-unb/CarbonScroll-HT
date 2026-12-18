# CarbonScroll-HT
**High-throughput screening of carbon nanoscrolls with atomistic simulation, extended Hückel theory, RACE descriptors, and interpretable machine learning.**

This repository provides a frozen, reproducible dataset of scrolls derived from a broad enumeration of planar sp² carbon allotropes. Simulation inputs, curated structures, property tables, machine-learning results, and publication-quality figures are organized for direct reuse. The benchmark is a geometry-specific comparison with spin-polarized SIESTA calculations; it is not a DFT validation of every screened configuration.

![Workflow and graphene-derived scroll benchmark: extended Hückel, AF and FM SIESTA](figures/fig1_method.png)

## Dataset at a glance

| Stage | Count |
|---|---:|
| Source planar carbon CIFs | 1,234 |
| Initial scrolls (a and b axial directions) | 2,468 |
| Individually valid relaxed scrolls | 2,466 |
| Complete parent pairs in the final analysis | 1,232 |
| Paired scroll configurations in the final manifest | 2,464 |
| Geometric RACE features used in machine learning | 576 |
| Dense EHT mesh | 256 k points (129 nonnegative samples) |

The original crystal structures are from **Shi et al.**, *High-Throughput Screening of Two-Dimensional Planar sp² Carbon Space Associated with a Labeled Quotient Graph*, J. Phys. Chem. Lett. **2021**, 12, 11511–11519, [DOI: 10.1021/acs.jpclett.1c03193](https://doi.org/10.1021/acs.jpclett.1c03193). Their [Supporting Information dataset](https://doi.org/10.1021/acs.jpclett.1c03193.s001) is distributed under **CC BY-NC 4.0**. All 1,234 input CIFs in this release are byte-identical to the published source archive. The scroll geometries, subsequent simulations and feature analyses are the contribution of CarbonScroll-HT. See [provenance](docs/PROVENANCE.md) and [data licensing](DATA_LICENSE.md).

## Download structures and data

| Resource | Content |
|---|---|
| [2D source structures](structures/2D/parent_cifs_1234.zip) | All 1,234 untouched planar input CIF files |
| [Original source supporting-information ZIP](structures/2D/shi2021_original_supporting_information.zip) | Original publisher/ Figshare deposit |
| [Initial scrolls](structures/scrolls/initial_xyz_2468.zip) | All 2,468 initial extended XYZ geometries |
| [Relaxed scrolls — CIF](structures/scrolls/relaxed_cifs_2466.zip) | All 2,466 individually valid relaxed scrolls |
| [Relaxed scrolls — extended XYZ](structures/scrolls/relaxed_xyz_2466.zip) | Exact frozen coordinates and periodic boundaries |
| [Per-structure simulation records](structures/scrolls/per_structure_results.zip) | MACE, RACE and EHT results/provenance |
| [Final paired manifest (long)](data/manifest_R6_paired_k256.csv) | 2,464 rows; one scroll per row; all features and properties |
| [Final paired manifest (wide)](data/manifest_R6_wide_k256.csv) | 1,232 rows; both a and b directions per row |
| [Feature dictionary](data/feature_dictionary.csv) | Identifiers, descriptors, targets, units and definitions |
| [Structure index](data/structures_index.csv) | Stable IDs, file paths, coordinate hashes and pairing |
| [Excluded configurations](data/excluded_configurations.csv) | Two nonconverged structures and the reason for exclusion |

The extended XYZ data are authoritative for the calculation: the periodicity is **(False, False, True)**, whereas CIF format does not explicitly preserve nonperiodic directions. Two otherwise valid geometries are retained in the structure archive but not used in the complete-pair analysis because their partner failed convergence.

## Scientific workflow

1. **Geometry generation:** map each planar allotrope into an Archimedean scroll along parent lattice directions a and b. The production initial inner radius is 6 Å, the pitch is 3.35 Å, there are two turns and transverse vacuum is 15 Å. The radius is an initial construction parameter, not a constraint on final radius.
2. **Relaxation and energetics:** MACE-MPA-0 medium plus PBE-D3(BJ), fixed axial cell and final maximum force ≤ 0.05 eV/Å. The relaxed energy per atom is a comparative energetic descriptor, not a matched-ribbon formation energy.
3. **Structural descriptors:** [RACE](https://github.com/tromer-unb/RACE), [JCTC, DOI 10.1021/acs.jctc.6c01111](https://doi.org/10.1021/acs.jctc.6c01111); radial, angular and joint distributions computed on the optimized scrolls. The full descriptor has 581 numeric values; 576 geometric values enter the ML models.
4. **Electronic properties:** [PyYAeHMOP](https://github.com/tromer-unb/PyYAeHMOP) extended Hückel theory, using the standard carbon 2s/2p parameter table, not a newly fitted nanotube-specific population. The 256-k mesh yields electronic energy, Fermi level, sampled band separations, DOS and mesh-refinement indicators.
5. **Benchmark:** fixed-geometry SIESTA AF/FM calculations for one graphene-derived scroll (ID 694). At the completed SCF mesh of 24, AF lies 1.61 meV/cell below FM; AF has a finite gap of 0.134 eV, while FM and non-spin-polarized EHT are qualitatively gapless. This motivates qualitative screening while acknowledging the absence of spin physics in EHT.
6. **Interpretable ML:** CART, Random Forest, Extra Trees and XGBoost, with fivefold parent-grouped cross-validation; paired a/b structures never span training and test folds. Training targets are the MACE-D3 energy per atom, signed dense-mesh EHT band separation and gap class (> 0.05 eV). Held-out predictions, feature selection, exact TreeSHAP and fitted models are provided.

## Quick start: inspect and reproduce figures locally

No job is run by GitHub. This repository contains **no automatic calculation workflow**; the following commands run only on a user's own computer.

```bash
git clone https://github.com/tromer-unb/CarbonScroll-HT.git
cd CarbonScroll-HT
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-analysis.txt
python scripts/unpack_data.py
python scripts/verify_release.py
bash reproduce_figures.sh
```

The default figure command uses the supplied frozen ML predictions and SHAP data rather than retraining. Figures are stored in [figures/](figures/) as 600 dpi PNGs and PDF (vector axes and text). To regenerate machine-learning models and then figures, explicitly run `bash reproduce_figures.sh --train`.

## Electronic data and DFT benchmark

- [DOS at σ = 0.05 eV](data/electronic_dense/dos_sigma050_all.npz) and [DOS at σ = 0.15 eV](data/electronic_dense/dos_sigma150_all.npz): exact archived DOS arrays for **all 2,464 scrolls**, indexed by ID and on a common 1,001-point E − E_F grid.
- [Dense calculation records](data/electronic_dense/all_result_records.zip): all scalar outputs and k-convergence metadata, including hashes for the original spectra.
- [Selected full spectra](data/electronic_dense/systems/): eigenvalue matrices, k points, weights, Fermi levels and DOS for IDs 694, 695, 1582, 1583, 1970 and 1971. This includes every spectrum required by the figure scripts.
- [DFT AF/FM benchmark](data/DFT_graphene_siesta/): SIESTA FDF inputs, C.psf, k mesh, band and SCF eigenvalues, converged SCF logs and fixed reference coordinates; [benchmark values](outputs/benchmark_graphene.json).

The complete full-band eigenvalue archive is about 4.1 GB and is intentionally not tracked in this Git repository. All final scalar features, all DOS curves, all relaxed coordinates, all result metadata, and every spectrum displayed in the figures are provided. Full spectra for any configuration can be regenerated locally using the supplied source. The manifest hashes of omitted spectra refer to the immutable original files, not to a recomputed file's binary bytes.

## Recalculate or extend the study (optional)

```bash
# One RACE descriptor from frozen relaxed geometry
python code/rerun_one.py --id 694 --method race --out runs/race_694
# One full EHT spectrum with the production mesh
python code/rerun_one.py --id 694 --method eht --nk 256 --out runs/eht_694
# Explicit batch replay, with 16 worker processes and one BLAS thread each
python scripts/replay_batch.py --method eht --workers 16 --threads 1 --out runs/eht_k256
# Optional MACE checkpoint download and verification
python scripts/fetch_mace_model.py
# Install simulation requirements in a compatible environment first
python code/rerun_one.py --id 694 --method relax --device cpu --out runs/mace_694
```

The optional high-throughput command is resumable; it does not overwrite the frozen dataset. See [reproduction guide](docs/REPRODUCE.md), [data dictionary](docs/DATA.md) and [scientific limitations](docs/LIMITATIONS.md). The production scripts are archived for provenance; the portable wrappers above are the recommended entry points. GPU/CPU numerical trajectories may differ; the archived relaxed XYZ files define the canonical inputs to RACE and EHT.

## Repository map

```text
structures/
  2D/                    Original supporting information and parent CIF archive
  scrolls/               Initial and relaxed structures, per-system records
data/                    Long/wide manifests, structure index, feature dictionary
  electronic_dense/       All DOS, dense metadata, selected full spectra
  DFT_graphene_siesta/    AF/FM benchmark files
code/                    Geometry, RACE, EHT, MACE, ML and figure source
scripts/                 Unpack, verify, optional batch replay, checkpoint retrieval
outputs/                 Frozen predictions, metrics, SHAP, benchmark and references
models/                  Trained ML artifacts (trusted local use only)
figures/                 Publication-quality PNG and PDF figures
docs/                    Detailed provenance, data contract and limitations
```

## Citation and reuse

Please cite Shi et al. for the source planar structures, the [RACE paper](https://doi.org/10.1021/acs.jctc.6c01111) for the descriptor, and this repository for the generated scrolls and analysis. See [references](outputs/references.bib), [CITATION.cff](CITATION.cff), [software license](LICENSE) and [data terms](DATA_LICENSE.md). PyYAeHMOP is a software repository; a journal publication is not yet claimed here. If a manuscript DOI becomes available, this repository's citation metadata can be updated.

**Research data:** computational screening, not experimental synthesis or a comprehensive validation of electronic, magnetic or mechanical properties.
