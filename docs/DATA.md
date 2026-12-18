# Data contract

The canonical long table is data/manifest_R6_paired_k256.csv: 2,464 rows, 638 columns. The wide table has 1,232 rows with columns for a and b. IDs are stable, not necessarily consecutive after exclusion. The parent grouping key is CIF; axis identifies periodic a/b. The feature dictionary enumerates all long-table columns.

## Inputs and targets

Use only the 576 columns beginning race_rdf_, race_adf_, or race_joint_ for the full geometric RACE ML benchmark. The other five descriptor values (number of atoms and atomic-number statistics) are exported but excluded from the geometric model. Never use target-derived columns, huckell values, MACE outputs, filenames or IDs as ML features when predicting those targets from geometry.

| ML task | Exact target |
|---|---|
| Energetic regression | mace_energy_per_atom_eV |
| Signed electronic regression | huckell_k256_sampled_indirect_gap_signed_eV |
| Exploratory classification | huckell_k256_sampled_gap_eV > 0.05 |

Negative signed band separation indicates overlap of the fixed band manifolds. The sampled nonnegative gap clips that separation at zero. The threshold labels are derived from EHT, not DFT labels. EHT electronic energy is a sum of occupied eigenvalues; it is not comparable as absolute total energy to MACE or DFT.

Additional quantities: D3 contribution, residual maximum force, optimization steps, Fermi energy, direct and indirect sampled separations, fixed-band VBM/CBM, occupied bandwidth, DOS near E_F with two broadenings, and 128–256 mesh differences.

## Access the entire DOS without recalculation

```python
import numpy as np
import matplotlib.pyplot as plt
with np.load("data/electronic_dense/dos_sigma050_all.npz", allow_pickle=False) as d:
    i = np.flatnonzero(d["id"] == 694)[0]
    plt.plot(d["energy_minus_fermi_eV"], d["dos_states_eV_atom"][i])
plt.xlabel("E - E_F (eV)")
plt.ylabel("DOS (states/eV/atom)")
plt.show()
```

Both DOS archives retain the original arrays from all 2,464 full spectra. The six bundled full spectra contain k_fraction, k_weights, eigenvalues_eV, fermi_eV, energy_minus_fermi_eV and DOS arrays. Full-band matrices for the other IDs are intentionally omitted from Git; they can be recreated. All metadata records are archived.

## Mapping structures

Run scripts/unpack_data.py to expand the archives to the original relative paths. The exact relaxed geometry path is recorded in structures_index.csv; the initial geometry path is in the long manifest and code/manifest.csv. CIFs are convenient for visualization, but extended XYZ preserves PBC and is authoritative for replay. The original source and the unpacked parent CIFs preserve file basenames.

## Machine learning outputs

The OOF prediction file records held-out predictions, fold assignments and targets. Metrics include MAE, RMSE, R², average precision, ROC AUC and balanced accuracy where applicable. Trained joblib models are trusted project artifacts; never load untrusted pickle/joblib files. `tree_shap_oof.npz` stores held-out contributions used in the SHAP figures.
