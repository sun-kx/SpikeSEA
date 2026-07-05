# RegimeFlow BIBM Minimal Code

This folder is a lightweight public code slice extracted from `RegimeFlowBIBM_PaperPack`.
It is intended for GitHub display and smoke-test reproducibility, not for shipping
the full paper artifact bundle.

## What Is Included

- `regimeflow_bibm/models.py`: RegimeFlow / SPIKESEA MIL model definitions.
- `regimeflow_bibm/dataset.py`: HDF5 WSI feature loading utilities.
- `regimeflow_bibm/train.py`: single-config training and evaluation entrypoint.
- `regimeflow_bibm/run_grid.py`: manifest-driven multi-run launcher.
- `configs/spikesea_smoke.ini`: small CPU smoke-test config.
- `scripts/create_smoke_data.py`: synthetic HDF5 feature generator.

The heavy paper-pack folders are intentionally excluded: checkpoints, copied
experiment directories, posthoc reports, registries, and local absolute-path
manifests.

## Quick Smoke Test

```bash
python scripts/create_smoke_data.py
python -m regimeflow_bibm.train configs/spikesea_smoke.ini --folds 0 --device cpu
```

Expected outputs are written under `outputs/smoke/` and are ignored by git.

## Data Format

Each slide feature file is an HDF5 file named `<slide_id>.h5` with:

- `features`: patch features with shape `[regions, 85, patch_dim]` or flattened
  `[regions * 85, patch_dim]`.
- `coords` optional coordinates with shape `[regions, 85, 2]` or `[regions, 2]`.

Optional CONCH-style anchor files are searched under:

```text
<conch_dir>/fold<fold>/<split>/<slide_id>.h5
```

with datasets:

- `image_features`: `[anchors, patch_dim]`
- `text_features`: `[anchors, patch_dim]`
- `scale_info`: optional string scale labels

Fold split files are NumPy object arrays saved as:

```python
np.save("fold0_train.npy", np.array([slide_ids, labels], dtype=object))
```

## GitHub Upload Notes

Upload this `RegimeFlowBIBM_GitHub_Minimal/` folder as the public code folder.
Do not upload the original `RegimeFlowBIBM_PaperPack/experiments/` directory or
any `.pth`, `.h5`, `.npy`, generated `.csv`, or local dataset path manifests.
