# GitHub Upload Checklist

Recommended public folder:

```text
RegimeFlowBIBM_GitHub_Minimal/
```

Commit these files:

- `README.md`
- `GITHUB_UPLOAD_CHECKLIST.md`
- `pyproject.toml`
- `requirements.txt`
- `.gitignore`
- `configs/spikesea_smoke.ini`
- `scripts/create_smoke_data.py`
- `regimeflow_bibm/*.py`

Do not commit generated or private artifacts:

- `data/example_smoke/`
- `outputs/`
- `experiments/`
- `checkpoints/`
- `*.pth`, `*.pt`, `*.ckpt`
- `*.h5`, `*.hdf5`, `*.npy`, `*.npz`
- local absolute-path manifests from the original paper pack

Smoke-test command before pushing:

```bash
python scripts/create_smoke_data.py
python -m regimeflow_bibm.train configs/spikesea_smoke.ini --folds 0 --device cpu
```
