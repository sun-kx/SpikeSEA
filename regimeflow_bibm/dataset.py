import glob
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import h5py
import torch
from torch.utils.data import Dataset


LABEL_DICT = {"Negative": 0, "Positive": 1, 0: 0, 1: 1}


def _split_conch_dirs(conch_dir: str) -> List[str]:
    """Allow a config to provide multiple read-only CONCH roots.

    Separators: semicolon or pipe. Commas are avoided because paths and config
    tooling sometimes use comma-separated values for other options.
    """
    if not conch_dir:
        return []
    text = str(conch_dir).strip()
    if not text:
        return []
    for sep in (";", "|"):
        if sep in text:
            return [x.strip() for x in text.split(sep) if x.strip()]
    return [text]


def _decode_list(values):
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


class WsiPathDataset(Dataset):
    def __init__(
        self,
        slide_ids,
        label_ids,
        data_dir: str,
        conch_dir: Optional[str] = None,
        fold: Optional[int] = None,
        split: Optional[str] = None,
        use_conch: bool = False,
        require_conch: bool = False,
        return_paths: bool = False,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.return_paths = return_paths
        self.use_conch = use_conch
        self.require_conch = require_conch
        self.conch_feat_dir = None
        conch_dirs = _split_conch_dirs(conch_dir or "")
        if (use_conch or require_conch) and len(conch_dirs) == 1 and conch_dirs[0] != "__mixed__" and fold is not None and split:
            self.conch_feat_dir = os.path.join(conch_dirs[0], f"fold{fold}", split)
            if not os.path.isdir(self.conch_feat_dir):
                print(f"Warning: CONCH split dir not found; will search per slide: {self.conch_feat_dir}")
                self.conch_feat_dir = None

        self.rows: List[Tuple[str, int, str, Optional[str], str, bool]] = []
        self.skipped_missing_conch = 0
        for sid, label in zip(slide_ids, label_ids):
            if isinstance(sid, dict):
                sample_type = str(sid.get("sample_type", ""))
                row_data_dir = str(sid.get("data_root_dir", data_dir))
                row_conch_dir = str(sid.get("conch_dir", conch_dir or ""))
                sid_value = sid.get("slide_id", sid.get("sid", sid.get("id", "")))
            else:
                sample_type = ""
                row_data_dir = data_dir
                row_conch_dir = conch_dir or ""
                sid_value = sid
            sid = str(sid_value.decode("utf-8") if isinstance(sid_value, bytes) else sid_value)
            feat_path = os.path.join(row_data_dir, f"{sid}.h5")
            if not os.path.isfile(feat_path):
                print(f"Warning: patch feature missing: {sid}")
                continue
            conch_path = None
            has_conch = False
            if self.use_conch or self.require_conch:
                conch_path = self._find_conch_path(row_conch_dir, fold, split, sid)
                has_conch = os.path.isfile(conch_path)
                if not has_conch:
                    if self.require_conch:
                        self.skipped_missing_conch += 1
                        print(f"Warning: CONCH feature missing; skip strict-anchor slide: {sid}")
                        continue
                    print(f"Warning: CONCH feature missing; keep patch-only slide: {sid}")
                    conch_path = None
                elif not self.use_conch:
                    conch_path = None
            self.rows.append((sid, LABEL_DICT[label], feat_path, conch_path, sample_type, has_conch))
        print(f"Loaded {len(self.rows)} samples from {split or 'split'} (use_conch={self.use_conch})")
        if self.require_conch and self.skipped_missing_conch:
            print(f"Skipped {self.skipped_missing_conch} samples without CONCH anchors from {split or 'split'}")

    def _find_conch_path(self, conch_dir: str, fold: Optional[int], split: Optional[str], sid: str) -> str:
        conch_dirs = _split_conch_dirs(conch_dir)
        if not conch_dirs:
            return ""
        all_candidates = []
        for root in conch_dirs:
            if not root or root == "__mixed__":
                continue
            candidates = []
            if fold is not None and split:
                candidates.append(os.path.join(root, f"fold{fold}", split, f"{sid}.h5"))
            if fold is not None:
                for split_name in ("train", "val", "test"):
                    candidates.append(os.path.join(root, f"fold{fold}", split_name, f"{sid}.h5"))
            candidates.append(os.path.join(root, f"{sid}.h5"))
            all_candidates.extend(candidates)
            for path in candidates:
                if path and os.path.isfile(path):
                    return path
            matches = glob.glob(os.path.join(root, "fold*", "*", f"{sid}.h5"))
            if matches:
                return matches[0]
        return all_candidates[0] if all_candidates else ""

    def __len__(self):
        return len(self.rows)

    def get_label(self, idx):
        return self.rows[idx][1]

    def __getitem__(self, idx):
        sid, label, feat_path, conch_path, sample_type, has_conch = self.rows[idx]
        meta = {"slide_id": sid, "sample_type": sample_type, "has_conch": int(has_conch)}
        if self.return_paths:
            return feat_path, conch_path or "", label, meta
        features, coords = load_feature_file(feat_path, conch_path if self.use_conch else None)
        return features, coords, label, meta


def _open_h5_with_retry(path: str, retries: int = 3, sleep_sec: float = 0.5):
    last_exc = None
    for attempt in range(retries):
        try:
            return h5py.File(path, "r")
        except OSError as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(sleep_sec * (attempt + 1))
    raise last_exc


def load_feature_file(feat_path: str, conch_path: Optional[str] = None):
    with _open_h5_with_retry(feat_path) as f:
        patch = torch.from_numpy(f["features"][:]).float()
        coords = None
        if "coords" in f:
            raw_coords = f["coords"][:]
            coords = raw_coords[:, 0, :] if raw_coords.ndim == 3 else raw_coords
            coords = torch.from_numpy(coords).float()

    if conch_path and os.path.isfile(conch_path):
        try:
            with _open_h5_with_retry(conch_path) as f:
                features: Dict[str, Any] = {
                    "patch": patch,
                    "conch_img": torch.from_numpy(f["image_features"][:]).float(),
                    "conch_text": torch.from_numpy(f["text_features"][:]).float(),
                }
                if "scale_info" in f:
                    features["scale_info"] = _decode_list(f["scale_info"][:])
                return features, coords
        except Exception as exc:
            print(f"Warning: failed to load CONCH features {conch_path}: {exc}")
    return patch, coords


def path_collate(batch):
    feat_paths = [x[0] for x in batch]
    conch_paths = [x[1] for x in batch]
    labels = torch.tensor([x[2] for x in batch], dtype=torch.long)
    slide_ids = [x[3] for x in batch]
    return feat_paths, conch_paths, labels, slide_ids


def feature_collate(batch):
    features = [x[0] for x in batch]
    coords = [x[1] for x in batch]
    labels = torch.tensor([x[2] for x in batch], dtype=torch.long)
    slide_ids = [x[3] for x in batch]
    return features, coords, labels, slide_ids


def to_device(features, device):
    if isinstance(features, dict):
        out = {"patch": features["patch"].to(device)}
        if out["patch"].ndim == 3:
            out["patch"] = out["patch"].unsqueeze(0)
        for key in ("conch_img", "conch_text"):
            if key in features:
                out[key] = features[key].to(device)
        if "coords" in features and features["coords"] is not None:
            coords = features["coords"]
            if not isinstance(coords, torch.Tensor):
                coords = torch.as_tensor(coords).float()
            out["coords"] = coords.to(device)
        if "scale_info" in features:
            out["scale_info"] = features["scale_info"]
        return out
    if features.ndim == 3:
        features = features.unsqueeze(0)
    return features.to(device)
