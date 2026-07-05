from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


SCALE_SLICES = {"5x": (0, 1), "10x": (1, 5), "20x": (5, 21), "40x": (21, 85)}
SCALE_ORDER = ["5x", "10x", "20x", "40x"]


class ABMILAttention(nn.Module):
    def __init__(self, dim: int, hidden_dim: Optional[int] = None, dropout: float = 0.25):
        super().__init__()
        hidden_dim = hidden_dim or dim // 2
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class GatedAttention(nn.Module):
    def __init__(self, dim: int, hidden_dim: Optional[int] = None, dropout: float = 0.25):
        super().__init__()
        hidden_dim = hidden_dim or dim // 2
        self.v = nn.Sequential(nn.Linear(dim, hidden_dim), nn.Tanh())
        self.u = nn.Sequential(nn.Linear(dim, hidden_dim), nn.Sigmoid())
        self.drop = nn.Dropout(dropout)
        self.w = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        return self.w(self.drop(self.v(x) * self.u(x))).squeeze(-1)


class ClasswiseAttention(nn.Module):
    def __init__(self, dim: int, num_classes: int, hidden_dim: Optional[int] = None, dropout: float = 0.25):
        super().__init__()
        hidden_dim = hidden_dim or dim // 2
        self.v = nn.Sequential(nn.Linear(dim, hidden_dim), nn.Tanh())
        self.u = nn.Sequential(nn.Linear(dim, hidden_dim), nn.Sigmoid())
        self.drop = nn.Dropout(dropout)
        self.w = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        return self.w(self.drop(self.v(x) * self.u(x)))


class TinyKANRouter(nn.Module):
    """Small RBF-style router for low-dimensional reliability gates."""

    def __init__(self, in_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.centers = nn.Parameter(torch.linspace(0.0, 1.0, 8).view(1, 1, 8))
        self.log_width = nn.Parameter(torch.zeros(1))
        self.proj = nn.Sequential(
            nn.Linear(in_dim * 8, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        x = x.clamp(0.0, 1.0).unsqueeze(-1)
        width = F.softplus(self.log_width) + 1e-3
        phi = torch.exp(-((x - self.centers) ** 2) / width)
        return torch.sigmoid(self.proj(phi.flatten(1))).squeeze(-1)


def _safe_std(x, dim=None, keepdim=False):
    if x.numel() <= 1:
        shape = [] if dim is None else list(x.shape)
        if dim is not None and not keepdim:
            del shape[dim]
        return torch.zeros(shape, device=x.device, dtype=x.dtype)
    return x.std(dim=dim, unbiased=False, keepdim=keepdim)


class MedMorphRouterMIL(nn.Module):
    """Morphology-aware conditional semantic evidence MIL.

    The model keeps a stable multi-scale visual field expert and routes
    semantic evidence through a sparse-event selector. `evidence_mode`
    controls which evidence modules are active; `router_mode` controls
    when semantic residuals are allowed to intervene.
    """

    def __init__(
        self,
        patch_dim: int = 512,
        num_classes: int = 2,
        backbone: str = "abmil",
        evidence_mode: str = "kalman_need",
        asset_mode: str = "",
        scale_strategy: str = "scale_concat",
        summary: str = "mean_var_ratio",
        dropout: float = 0.25,
        evidence_temp: float = 0.25,
        text_weight: float = 0.20,
        residual_weight: float = 0.10,
        eta_max: float = 1.00,
        residual_clamp: float = 1.50,
        null_strength: float = 0.00,
        topq: float = 0.05,
        aux_residual_weight: float = 0.001,
        error_aux_weight: float = 0.00,
        cf_aux_weight: float = 0.00,
        visual_need_power: float = 1.0,
        visual_need_floor: float = 0.0,
        lowrank_k: int = 4,
        spike_ratio: float = 0.03,
        router_mode: str = "morphoroute_lite",
        gate_sparsity_weight: float = 0.0005,
        easy_case_power: float = 1.0,
        hardcase_floor: float = 0.05,
        domain_context: str = "",
        domain_gate_bias: float = 1.0,
    ):
        super().__init__()
        self.patch_dim = patch_dim
        self.num_classes = num_classes
        self.backbone = backbone.lower()
        self.evidence_mode = evidence_mode or asset_mode or "kalman_need"
        self.asset_mode = asset_mode or self.evidence_mode
        self.scale_strategy = scale_strategy
        self.summary = summary
        self.evidence_temp = evidence_temp
        self.text_weight = text_weight
        self.residual_weight = residual_weight
        self.eta_max = eta_max
        self.residual_clamp = residual_clamp
        self.null_strength = null_strength
        self.topq = topq
        self.aux_residual_weight = aux_residual_weight
        self.error_aux_weight = error_aux_weight
        self.cf_aux_weight = cf_aux_weight
        self.visual_need_power = visual_need_power
        self.visual_need_floor = visual_need_floor
        self.lowrank_k = lowrank_k
        self.spike_ratio = spike_ratio
        self.router_mode = (router_mode or evidence_mode or "morphoroute_lite").lower()
        self.gate_sparsity_weight = gate_sparsity_weight
        self.easy_case_power = easy_case_power
        self.hardcase_floor = hardcase_floor
        self.domain_context = (domain_context or "").lower()
        self.domain_gate_bias = domain_gate_bias
        self.last_diagnostics: Dict = {}
        self.public_backbone = self.backbone in {
            "mean_pool",
            "max_pool",
            "clam",
            "clam_sb",
            "clam_mb",
            "dsmil",
            "dtfd",
            "dtfd_mil",
            "patch_gcn",
            "patch_gcn_style",
            "patchgcn",
            "transmil",
            "nystrommil",
        }

        self.embed_dim = patch_dim if summary == "mean" else 2 * patch_dim + 1
        if self.backbone == "gated":
            self.attention = GatedAttention(patch_dim, dropout=dropout)
        else:
            self.attention = ABMILAttention(patch_dim, dropout=dropout)

        if self.public_backbone:
            self.public_max_tokens = 512
            self.public_multiscale_proj = nn.Sequential(
                nn.Linear(patch_dim * len(SCALE_ORDER), patch_dim),
                nn.LayerNorm(patch_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.public_token_proj = nn.Sequential(
                nn.Linear(patch_dim, patch_dim),
                nn.LayerNorm(patch_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.public_classifier = nn.Linear(patch_dim, num_classes)
            self.public_attention = GatedAttention(patch_dim, dropout=dropout)
            self.clam_class_attention = ClasswiseAttention(patch_dim, num_classes, dropout=dropout)
            self.clam_classifiers = nn.ModuleList([nn.Linear(patch_dim, 1) for _ in range(num_classes)])
            self.instance_classifier = nn.Linear(patch_dim, num_classes)
            self.dtfd_bag_attention = GatedAttention(patch_dim, dropout=dropout)
            self.patch_gcn_update = nn.Sequential(
                nn.Linear(patch_dim * 2, patch_dim),
                nn.LayerNorm(patch_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(patch_dim, patch_dim),
            )
            self.patch_gcn_norm = nn.LayerNorm(patch_dim)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=patch_dim,
                nhead=4,
                dim_feedforward=patch_dim * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            self.transmil_cls = nn.Parameter(torch.zeros(1, 1, patch_dim))
            self.transmil_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
            self.nystrom_landmarks = nn.Parameter(torch.randn(1, 32, patch_dim) * 0.02)
            self.nystrom_landmark_attn = nn.MultiheadAttention(patch_dim, num_heads=4, dropout=dropout, batch_first=True)
            self.nystrom_token_attn = nn.MultiheadAttention(patch_dim, num_heads=4, dropout=dropout, batch_first=True)
            self.nystrom_norm = nn.LayerNorm(patch_dim)

        self.visual_fusion = nn.Sequential(
            nn.Linear(self.embed_dim * len(SCALE_ORDER), self.embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.visual_classifier = nn.Sequential(
            nn.Linear(self.embed_dim, patch_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(patch_dim, num_classes),
        )

        self.base_dim = len(SCALE_ORDER) * 8 + 15
        self.hyper_dim = 16
        self.wavelet_dim = 16
        self.prototype_dim = 16
        self.lowrank_dim = 8
        self.scan_dim = 16
        self.extra_dim = self.hyper_dim + self.wavelet_dim + self.prototype_dim + self.lowrank_dim + self.scan_dim
        self.stats_dim = self.base_dim + self.extra_dim + 4

        self.scan_proj = nn.Linear(patch_dim * 2, 64)
        self.scan_gru = nn.GRU(input_size=64, hidden_size=64, batch_first=True)
        self.scan_out = nn.Linear(64, self.scan_dim)
        self.lowrank_basis = nn.Parameter(F.normalize(torch.randn(8, patch_dim), dim=-1))
        self.lowrank_router = nn.Sequential(nn.Linear(patch_dim, 64), nn.ReLU(), nn.Linear(64, 8))

        self.sem_mlp = nn.Sequential(
            nn.Linear(self.stats_dim, 192),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(192, 96),
            nn.ReLU(),
        )
        self.delta_head = nn.Linear(96, num_classes)
        self.v2_residual_head = nn.Linear(96, num_classes)
        self.v2_scan_head = nn.Linear(96, num_classes)
        self.v2_flow_head = nn.Linear(96, num_classes)
        self.v2_kan_head = nn.Linear(96, num_classes)
        self.gate_head = nn.Sequential(nn.Linear(self.stats_dim, 96), nn.ReLU(), nn.Linear(96, 1))
        self.temp_head = nn.Sequential(nn.Linear(self.stats_dim, 64), nn.ReLU(), nn.Linear(64, 1))
        self.kan_gate = TinyKANRouter(12)

    @staticmethod
    def _scalar(x):
        return float(torch.nan_to_num(x.detach(), nan=0.0, posinf=0.0, neginf=0.0).cpu())

    def _prepare_patch(self, patch):
        if patch.ndim == 4:
            patch = patch.squeeze(0)
        if patch.ndim == 2:
            n = patch.size(0) // 85
            if n > 0 and n * 85 == patch.size(0):
                patch = patch.view(n, 85, patch.size(-1))
        return patch

    def _flat_patch(self, patch):
        patch = self._prepare_patch(patch)
        return patch.reshape(-1, patch.size(-1)) if patch.ndim == 3 else patch

    def _split_scales(self, patch) -> Dict[str, torch.Tensor]:
        patch = self._prepare_patch(patch)
        if patch.ndim == 2:
            return {"flat": patch}
        return {s: patch[:, a:b, :].reshape(-1, patch.size(-1)) for s, (a, b) in SCALE_SLICES.items()}

    def _summarize(self, x, alpha, ratio=None):
        mu = (alpha.unsqueeze(1) * x).sum(dim=0)
        if self.summary == "mean":
            return mu
        var = ((x - mu.unsqueeze(0)) ** 2 * alpha.unsqueeze(1)).sum(dim=0)
        r = torch.zeros(1, device=x.device) if ratio is None else ratio.view(1)
        return torch.cat([mu, var, r], dim=0)

    def _visual_aggregate(self, x):
        x = F.normalize(x, dim=-1)
        logits = self.attention(x)
        alpha = F.softmax(logits, dim=0)
        z = self._summarize(x, alpha)
        entropy = -(alpha * torch.log(alpha + 1e-8)).sum() / torch.log(torch.tensor(float(x.size(0)), device=x.device))
        info = {
            "num_instances": int(x.size(0)),
            "attn_entropy": self._scalar(entropy),
            "attn_max": self._scalar(alpha.max()),
            "attn_top20_mass": self._scalar(alpha.topk(min(20, x.size(0))).values.sum()),
        }
        return z, alpha, info

    def _visual_forward(self, patch):
        scale_features = self._split_scales(patch)
        zs, infos = [], {}
        for scale in SCALE_ORDER:
            z_s, _, info_s = self._visual_aggregate(scale_features[scale])
            zs.append(z_s)
            infos[scale] = info_s
        z = self.visual_fusion(torch.cat(zs).unsqueeze(0)).squeeze(0)
        logits = self.visual_classifier(z.unsqueeze(0))
        return logits, z, scale_features, infos

    def _public_tokens(self, patch):
        patch = self._prepare_patch(patch)
        if patch.ndim == 3:
            patch = F.normalize(patch, dim=-1)
            pieces = []
            for scale in SCALE_ORDER:
                a, b = SCALE_SLICES[scale]
                pieces.append(patch[:, a:b, :].mean(dim=1))
            tokens = self.public_multiscale_proj(torch.cat(pieces, dim=-1))
        else:
            tokens = patch
        tokens = F.normalize(tokens, dim=-1)
        if tokens.size(0) > self.public_max_tokens:
            idx = torch.linspace(0, tokens.size(0) - 1, self.public_max_tokens, device=tokens.device).long()
            tokens = tokens.index_select(0, idx)
        return self.public_token_proj(tokens)

    def _public_token_coords(self, features, token_count, device):
        parent_count = token_count
        if isinstance(features, dict) and "patch" in features:
            patch = self._prepare_patch(features["patch"])
            if patch.ndim == 3:
                parent_count = patch.size(0)
            elif patch.ndim == 2 and patch.size(0) > 0:
                parent_count = patch.size(0)
        if not isinstance(features, dict) or "coords" not in features or features["coords"] is None:
            pos = torch.arange(token_count, device=device, dtype=torch.float32)
            return torch.stack([pos, torch.zeros_like(pos)], dim=1)
        coords = features["coords"]
        if not isinstance(coords, torch.Tensor):
            coords = torch.as_tensor(coords)
        coords = coords.to(device=device, dtype=torch.float32)
        while coords.ndim > 2 and coords.size(0) == 1:
            coords = coords.squeeze(0)
        if coords.ndim == 3:
            coords = coords.mean(dim=1)
        if coords.ndim != 2 or coords.size(-1) < 2:
            pos = torch.arange(token_count, device=device, dtype=torch.float32)
            return torch.stack([pos, torch.zeros_like(pos)], dim=1)
        coords = coords[:, :2]
        if coords.size(0) == token_count:
            return coords
        if coords.size(0) == parent_count and parent_count > token_count:
            idx = torch.linspace(0, parent_count - 1, token_count, device=device).long()
            return coords.index_select(0, idx)
        if coords.size(0) >= parent_count * 85 and parent_count > 0:
            parent_coords = coords[: parent_count * 85].view(parent_count, 85, 2).mean(dim=1)
            if parent_count > token_count:
                idx = torch.linspace(0, parent_count - 1, token_count, device=device).long()
                return parent_coords.index_select(0, idx)
            return parent_coords[:token_count]
        if coords.size(0) >= token_count * 85 and token_count > 0:
            return coords[: token_count * 85].view(token_count, 85, 2).mean(dim=1)
        if coords.size(0) > token_count:
            idx = torch.linspace(0, coords.size(0) - 1, token_count, device=device).long()
            return coords.index_select(0, idx)
        if coords.size(0) < token_count:
            pad = coords[-1:].expand(token_count - coords.size(0), -1)
            return torch.cat([coords, pad], dim=0)
        return coords

    def _clam_instance_aux(self, h, label):
        if label is None or h.size(0) < 4:
            return torch.zeros((), device=h.device)
        inst_logits = self.instance_classifier(h)
        k = max(1, min(8, h.size(0) // 4))
        prob_pos = torch.softmax(inst_logits.detach(), dim=1)[:, 1]
        top_idx = prob_pos.topk(k).indices
        bot_idx = prob_pos.topk(k, largest=False).indices
        slide_label = int(label.view(-1)[0].detach().cpu())
        if slide_label == 1:
            idx = torch.cat([top_idx, bot_idx], dim=0)
            targets = torch.cat([
                torch.ones(k, device=h.device, dtype=torch.long),
                torch.zeros(k, device=h.device, dtype=torch.long),
            ])
        else:
            idx = torch.cat([top_idx, bot_idx], dim=0)
            targets = torch.zeros(2 * k, device=h.device, dtype=torch.long)
        return F.cross_entropy(inst_logits.index_select(0, idx), targets)

    def _dtfd_visual_forward(self, h, label=None):
        if h.size(0) < 8:
            a = F.softmax(self.public_attention(h), dim=0)
            z = (a.unsqueeze(1) * h).sum(dim=0)
            return self.public_classifier(z.unsqueeze(0)), torch.zeros((), device=h.device)
        num_groups = max(2, min(8, h.size(0) // 64 if h.size(0) >= 64 else 2))
        chunks = torch.chunk(h, num_groups, dim=0)
        bag_z, pseudo_logits = [], []
        for chunk in chunks:
            a = F.softmax(self.public_attention(chunk), dim=0)
            z_i = (a.unsqueeze(1) * chunk).sum(dim=0)
            bag_z.append(z_i)
            pseudo_logits.append(self.public_classifier(z_i.unsqueeze(0)).squeeze(0))
        bag_z = torch.stack(bag_z, dim=0)
        pseudo_logits = torch.stack(pseudo_logits, dim=0)
        a2 = F.softmax(self.dtfd_bag_attention(bag_z), dim=0)
        z = (a2.unsqueeze(1) * bag_z).sum(dim=0)
        logits = self.public_classifier(z.unsqueeze(0)) + 0.25 * pseudo_logits.mean(dim=0, keepdim=True)
        aux = torch.zeros((), device=h.device)
        if label is not None:
            targets = label.view(-1).expand(pseudo_logits.size(0))
            aux = self.aux_residual_weight * F.cross_entropy(pseudo_logits, targets)
        return logits, aux

    def _patch_gcn_visual_forward(self, h, coords):
        if h.size(0) < 4:
            a = F.softmax(self.public_attention(h), dim=0)
            z = (a.unsqueeze(1) * h).sum(dim=0)
            return self.public_classifier(z.unsqueeze(0))
        coords = coords.to(device=h.device, dtype=h.dtype)
        coords = (coords - coords.mean(dim=0, keepdim=True)) / coords.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
        dist = torch.cdist(coords.unsqueeze(0), coords.unsqueeze(0)).squeeze(0)
        k = max(2, min(8, h.size(0) - 1))
        nn_idx = dist.topk(k + 1, largest=False).indices[:, 1:]
        neigh = h.index_select(0, nn_idx.reshape(-1)).view(h.size(0), k, h.size(1)).mean(dim=1)
        msg = self.patch_gcn_update(torch.cat([h, neigh], dim=1))
        h_g = self.patch_gcn_norm(h + msg)
        a = F.softmax(self.public_attention(h_g), dim=0)
        z = (a.unsqueeze(1) * h_g).sum(dim=0)
        return self.public_classifier(z.unsqueeze(0))

    def _public_visual_forward(self, features, label=None):
        patch = features["patch"] if isinstance(features, dict) else features
        h = self._public_tokens(patch)
        mode = self.backbone
        aux = torch.zeros((), device=h.device)

        if mode == "mean_pool":
            z = h.mean(dim=0)
            logits = self.public_classifier(z.unsqueeze(0))
        elif mode == "max_pool":
            z = h.max(dim=0).values
            logits = self.public_classifier(z.unsqueeze(0))
        elif mode in {"clam", "clam_sb"}:
            a = F.softmax(self.public_attention(h), dim=0)
            z = (a.unsqueeze(1) * h).sum(dim=0)
            logits = self.public_classifier(z.unsqueeze(0))
            aux = self.aux_residual_weight * self._clam_instance_aux(h, label)
        elif mode == "clam_mb":
            a = F.softmax(self.clam_class_attention(h).transpose(0, 1), dim=1)
            zs = a @ h
            class_logits = [clf(zs[i : i + 1]) for i, clf in enumerate(self.clam_classifiers)]
            logits = torch.cat(class_logits, dim=1)
            aux = self.aux_residual_weight * self._clam_instance_aux(h, label)
        elif mode == "dsmil":
            inst_logits = self.instance_classifier(h)
            critical_idx = inst_logits[:, 1].argmax()
            query = h[critical_idx : critical_idx + 1]
            attn = F.softmax((h @ query.t()).squeeze(1) / (h.size(1) ** 0.5), dim=0)
            z = (attn.unsqueeze(1) * h).sum(dim=0)
            logits = self.public_classifier(z.unsqueeze(0)) + inst_logits.max(dim=0).values.unsqueeze(0)
        elif mode in {"dtfd", "dtfd_mil"}:
            logits, aux = self._dtfd_visual_forward(h, label)
        elif mode in {"patch_gcn", "patch_gcn_style", "patchgcn"}:
            coords = self._public_token_coords(features, h.size(0), h.device)
            logits = self._patch_gcn_visual_forward(h, coords)
        elif mode == "transmil":
            x = torch.cat([self.transmil_cls.expand(1, -1, -1), h.unsqueeze(0)], dim=1)
            z = self.transmil_encoder(x)[:, 0, :]
            logits = self.public_classifier(z)
        elif mode == "nystrommil":
            tokens = h.unsqueeze(0)
            landmarks = self.nystrom_landmarks.expand(tokens.size(0), -1, -1)
            landmarks, _ = self.nystrom_landmark_attn(landmarks, tokens, tokens)
            refined, _ = self.nystrom_token_attn(landmarks, landmarks, landmarks)
            z = self.nystrom_norm(refined.mean(dim=1))
            logits = self.public_classifier(z)
        else:
            a = F.softmax(self.public_attention(h), dim=0)
            z = (a.unsqueeze(1) * h).sum(dim=0)
            logits = self.public_classifier(z.unsqueeze(0))

        public_info = {
            "public_baseline": {
                "num_instances": int(h.size(0)),
                "backbone_code": float(abs(hash(mode)) % 1000),
                "backbone_name": mode,
            }
        }
        return torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0), aux, public_info

    def _public_baseline_forward(self, features, label=None):
        logits, aux, public_info = self._public_visual_forward(features, label)
        self.last_diagnostics = {"visual": public_info, "semantic": {"has_anchors": 0}}
        return logits, aux

    def _anchor_scales(self, features, k):
        scale_info = features.get("scale_info")
        if isinstance(scale_info, (list, tuple)) and scale_info:
            return [str(x) for x in scale_info[:k]]
        return [SCALE_ORDER[i % len(SCALE_ORDER)] for i in range(k)]

    def _anchors(self, features):
        image = features.get("conch_img")
        text = features.get("conch_text")
        if image is None or text is None or image.numel() == 0 or text.numel() == 0:
            return None, None, []
        if image.ndim == 3:
            image = image.squeeze(0)
        if text.ndim == 3:
            text = text.squeeze(0)
        k = min(image.size(0), text.size(0), 16)
        return F.normalize(image[:k], dim=-1), F.normalize(text[:k], dim=-1), self._anchor_scales(features, k)

    def _anchor_residual(self, image, text):
        if "image_only" in self.evidence_mode:
            return image
        if "text_only" in self.evidence_mode:
            return text
        proj = (text * image).sum(dim=1, keepdim=True) * image
        residual = text - proj
        if "denoise" in self.evidence_mode:
            residual = 0.75 * residual + 0.25 * residual.mean(dim=0, keepdim=True)
        return F.normalize(residual, dim=-1)

    def _reliability(self, image, text, anchor_scales, scale_features):
        k = image.size(0)
        agreement = (image * text).sum(dim=1)
        q_agree = ((agreement + 1.0) * 0.5).clamp(0.0, 1.0)
        validity = []
        for m in range(k):
            scale = anchor_scales[m] if anchor_scales[m] in scale_features else SCALE_ORDER[m % 4]
            x = F.normalize(scale_features[scale], dim=-1)
            sim = x @ image[m].unsqueeze(1)
            validity.append(sim.flatten().topk(max(1, min(16, sim.numel()))).values.mean())
        validity = torch.stack(validity)
        q_valid = ((validity + 1.0) * 0.5).clamp(0.0, 1.0)
        if k > 1:
            sim_text = text @ text.t()
            eye = torch.eye(k, device=text.device, dtype=torch.bool)
            consensus = sim_text.masked_fill(eye, 0.0).sum(dim=1) / max(1, k - 1)
            novelty = ((1.0 - consensus) * 0.5).clamp(0.0, 1.0)
        else:
            novelty = torch.zeros(k, device=text.device)
        q = torch.ones_like(q_agree) if "no_reliability" in self.evidence_mode else (q_agree * q_valid).clamp(0.0, 1.0)
        info = {
            "anchor_agreement_mean": self._scalar(agreement.mean()),
            "anchor_validity_mean": self._scalar(validity.mean()),
            "anchor_reliability_mean": self._scalar(q.mean()),
            "anchor_novelty_mean": self._scalar(novelty.mean()),
        }
        return q, q_agree, novelty, info

    def _evidence_for_scale(self, x, image, text, residual, q, q_agree):
        x = F.normalize(x, dim=-1)
        e_img = x @ image.t()
        e_txt = x @ text.t()
        e_res = x @ residual.t()
        score = e_img
        if "image_only" not in self.evidence_mode:
            score = score + self.text_weight * q_agree.view(1, -1) * e_txt
        if "no_residual" not in self.evidence_mode and "image_only" not in self.evidence_mode and "text_only" not in self.evidence_mode:
            score = score + self.residual_weight * q.view(1, -1) * e_res
        null = torch.full((score.size(0), 1), self.null_strength, device=x.device, dtype=x.dtype)
        transport = F.softmax(torch.cat([null, score / max(self.evidence_temp, 1e-4)], dim=1), dim=1)
        p_null, p = transport[:, 0], transport[:, 1:]
        weighted = p * q.view(1, -1)
        denom = weighted.sum(dim=1).clamp_min(1e-6)
        patch_evidence = (weighted * e_res).sum(dim=1) / denom
        uncert = (weighted * (e_res - patch_evidence.unsqueeze(1)) ** 2).sum(dim=1) / denom
        centered = (patch_evidence - patch_evidence.mean()) / patch_evidence.std(unbiased=False).clamp_min(1e-6)
        bias = torch.tanh(centered) * torch.sigmoid(-uncert)
        topk = max(1, int(self.topq * bias.numel()))
        p_anchor = p.mean(dim=0)
        anchor_entropy = -(p_anchor * torch.log(p_anchor + 1e-8)).sum() / torch.log(torch.tensor(float(max(2, p.size(1))), device=x.device))
        slot_entropy = -(p * torch.log(p + 1e-8)).sum(dim=1).mean() / torch.log(torch.tensor(float(p.size(1) + 1), device=x.device))
        stats = torch.stack([
            bias.mean(),
            bias.topk(topk).values.mean(),
            bias.var(unbiased=False),
            (bias > 0).float().mean(),
            p_null.mean(),
            slot_entropy,
            anchor_entropy,
            uncert.mean(),
        ])
        return stats, bias, p, p_null

    def _haar_stats(self, v, want="all"):
        if v.numel() < 2:
            return torch.zeros(16, device=v.device)
        if v.numel() % 2 == 1:
            v = v[:-1]
        lo = 0.5 * (v[0::2] + v[1::2])
        hi = 0.5 * (v[0::2] - v[1::2])
        bands = [lo, hi, hi.clamp_min(0), (-hi).clamp_min(0)]
        out = []
        for b in bands:
            if want == "ll" and b is not lo:
                b = torch.zeros_like(b)
            if want == "hh" and b is not hi:
                b = torch.zeros_like(b)
            out.extend([b.mean(), b.abs().mean(), b.var(unbiased=False), b.abs().topk(max(1, min(5, b.numel()))).values.mean()])
        return torch.stack(out)

    def _active_modules(self):
        mode = self.evidence_mode.lower()
        if mode in ("visual_only", "none"):
            return {key: False for key in ("hyper", "wavelet", "prototype", "lowrank", "scan")}
        module_tokens = ("hyper", "wavelet", "prototype", "lowrank", "scan", "mamba", "flow")
        full = any(token in mode for token in ("full", "all_modules", "pathoevidence"))
        legacy_default = not mode.startswith("v2_") and not any(token in mode for token in module_tokens)
        return {
            "hyper": full or legacy_default or "hyper" in mode,
            "wavelet": full or legacy_default or "wavelet" in mode or "spectrum" in mode,
            "prototype": full or legacy_default or "prototype" in mode or "slot" in mode,
            "lowrank": full or legacy_default or "lowrank" in mode,
            "scan": full or legacy_default or "scan" in mode or "mamba" in mode or "flow" in mode,
        }

    @staticmethod
    def _zeros(dim, device):
        return torch.zeros(dim, device=device)

    def _parent_coords(self, features, r, device):
        if not isinstance(features, dict) or "coords" not in features or features["coords"] is None:
            return None
        coords = features["coords"]
        if not isinstance(coords, torch.Tensor):
            coords = torch.as_tensor(coords)
        coords = coords.to(device=device, dtype=torch.float32)
        while coords.ndim > 2 and coords.size(0) == 1:
            coords = coords.squeeze(0)
        if coords.ndim == 3:
            if coords.size(0) == r and coords.size(1) >= 1:
                coords = coords[:, 0, :]
            else:
                coords = coords.reshape(-1, coords.size(-1))
        if coords.ndim != 2 or coords.size(-1) < 2:
            return None
        if coords.size(0) == r:
            return coords[:, :2]
        if coords.size(0) >= r * 85 and r > 0:
            return coords[: r * 85].view(r, 85, -1)[:, 0, :2]
        return None

    def _coords_to_grid(self, values, coords):
        if coords is None or values.numel() < 4 or coords.size(0) != values.numel():
            return None
        coords = coords.to(device=values.device, dtype=values.dtype)
        grid_size = min(32, max(4, int(values.numel() ** 0.5) + 1))
        mins = coords.min(dim=0).values[:2]
        spans = (coords.max(dim=0).values[:2] - mins).clamp_min(1e-6)
        xy = ((coords[:, :2] - mins) / spans * (grid_size - 1)).long().clamp(0, grid_size - 1)
        grid = torch.zeros(grid_size, grid_size, device=values.device, dtype=values.dtype)
        count = torch.zeros_like(grid)
        grid.index_put_((xy[:, 1], xy[:, 0]), values, accumulate=True)
        count.index_put_((xy[:, 1], xy[:, 0]), torch.ones_like(values), accumulate=True)
        return grid / count.clamp_min(1.0)

    def _haar2d_stats(self, grid, want="all"):
        h, w = grid.shape
        if h < 2 or w < 2:
            return torch.zeros(16, device=grid.device, dtype=grid.dtype)
        h = h - h % 2
        w = w - w % 2
        a = grid[:h:2, :w:2]
        b = grid[1:h:2, :w:2]
        c = grid[:h:2, 1:w:2]
        d = grid[1:h:2, 1:w:2]
        ll = 0.25 * (a + b + c + d)
        lh = 0.25 * (a + b - c - d)
        hl = 0.25 * (a - b + c - d)
        hh = 0.25 * (a - b - c + d)
        bands = [("ll", ll), ("lh", lh), ("hl", hl), ("hh", hh)]
        out = []
        for name, band in bands:
            if want == "ll" and name != "ll":
                band = torch.zeros_like(band)
            if want == "hh" and name != "hh":
                band = torch.zeros_like(band)
            flat = band.flatten()
            out.extend([
                flat.mean(),
                flat.abs().mean(),
                flat.var(unbiased=False),
                flat.abs().topk(max(1, min(5, flat.numel()))).values.mean(),
            ])
        return torch.stack(out)

    def _wavelet_stats(self, values, coords, want="all"):
        grid = self._coords_to_grid(values, coords)
        if grid is not None:
            return self._haar2d_stats(grid, want), True
        return self._haar_stats(values, want), False

    def _parent_tensor(self, patch):
        patch = self._prepare_patch(patch)
        if patch.ndim == 2:
            n = patch.size(0) // 85
            patch = patch[: n * 85].view(max(1, n), 85, patch.size(-1))
        return F.normalize(patch, dim=-1)

    def _module_stats(self, features, scale_bias, scale_p, image, text, residual, q):
        device = next(iter(scale_bias.values())).device
        active = self._active_modules()
        patch = features["patch"] if isinstance(features, dict) else features
        parent = self._parent_tensor(patch)
        r = parent.size(0)
        parent_scale_means = []
        for scale in SCALE_ORDER:
            a, b = SCALE_SLICES[scale]
            flat = scale_bias[scale]
            vals = flat.view(r, b - a).mean(dim=1)
            parent_scale_means.append(vals)
        parent_map = torch.stack(parent_scale_means, dim=1)
        parent_mean = parent_map.mean(dim=1)
        cross_std = parent_map.std(dim=1, unbiased=False)
        resonance = parent_map.mean(dim=1) - cross_std
        discord = cross_std
        anchor_profiles = []
        for scale in SCALE_ORDER:
            a, b = SCALE_SLICES[scale]
            p_s = scale_p[scale]
            if p_s.numel() and p_s.size(0) == r * (b - a):
                anchor_profiles.append(p_s.view(r, b - a, -1).mean(dim=1))
        if anchor_profiles:
            parent_anchor = torch.stack(anchor_profiles, dim=1).mean(dim=1)
            anchor_mass = parent_anchor.mean(dim=0)
            anchor_entropy = -(anchor_mass * torch.log(anchor_mass + 1e-8)).sum() / torch.log(
                torch.tensor(float(max(2, anchor_mass.numel())), device=device)
            )
            co = parent_anchor.t() @ parent_anchor / max(1, r)
            if co.numel() > 1:
                eye = torch.eye(co.size(0), device=device, dtype=torch.bool)
                co_vals = co.masked_select(~eye)
            else:
                co_vals = co.flatten()
            anchor_co_mean = co_vals.mean() if co_vals.numel() else torch.zeros((), device=device)
            anchor_co_max = co_vals.max() if co_vals.numel() else torch.zeros((), device=device)
            anchor_dominance = anchor_mass.max()
        else:
            anchor_entropy = torch.zeros((), device=device)
            anchor_co_mean = torch.zeros((), device=device)
            anchor_co_max = torch.zeros((), device=device)
            anchor_dominance = torch.zeros((), device=device)
        hyper = torch.stack([
            parent_mean.mean(), parent_mean.max(), parent_mean.var(unbiased=False), parent_mean.topk(max(1, min(8, r))).values.mean(),
            cross_std.mean(), cross_std.max(), resonance.mean(), resonance.max(),
            discord.mean(), discord.max(), parent_map[:, -1].mean() - parent_map[:, 0].mean(),
            (parent_map[:, -1] > parent_map[:, 0]).float().mean(),
            anchor_co_mean, anchor_co_max, anchor_entropy, anchor_dominance,
        ])

        wave_source = parent_mean
        if "wavelet_sem" in self.evidence_mode or "wavelet" in self.evidence_mode:
            wave_source = resonance if "sem" in self.evidence_mode else parent_mean
        if active["wavelet"]:
            parent_coords = self._parent_coords(features, r, device)
            wavelet, wavelet_2d = self._wavelet_stats(
                wave_source,
                parent_coords,
                "ll" if "wavelet_ll" in self.evidence_mode else "hh" if "wavelet_hh" in self.evidence_mode else "all",
            )
        else:
            wavelet = self._zeros(self.wavelet_dim, device)
            wavelet_2d = False

        flat = self._flat_patch(parent) if (active["prototype"] or active["lowrank"]) else None
        zero = torch.zeros((), device=device)
        proto_top = zero
        lowrank_score = zero
        if active["prototype"]:
            query = residual
            if "prototype_image" in self.evidence_mode:
                query = image
            if "prototype_text" in self.evidence_mode:
                query = text
            sim = F.normalize(flat, dim=-1) @ F.normalize(query, dim=-1).t()
            p = F.softmax(sim / max(self.evidence_temp, 1e-4), dim=0)
            abundance = p.mean(dim=0)
            top = sim.topk(max(1, min(20, sim.size(0))), dim=0).values.mean(dim=0)
            var = ((sim - (p * sim).sum(dim=0, keepdim=True)) ** 2 * p).sum(dim=0)
            proto = torch.stack([
                abundance.mean(), abundance.max(), _safe_std(abundance), top.mean(),
                top.max(), _safe_std(top), var.mean(), var.max(),
                q.mean(), _safe_std(q), sim.mean(), sim.max(),
                (sim > 0).float().mean(), parent_mean.mean(), resonance.mean(), discord.mean(),
            ])
            proto_top = top.mean()
        else:
            proto = self._zeros(self.prototype_dim, device)

        if active["lowrank"]:
            basis = F.normalize(self.lowrank_basis[: self.lowrank_k], dim=-1)
            anchor_summary = residual.mean(dim=0)
            weights = F.softmax(self.lowrank_router(anchor_summary.unsqueeze(0)).squeeze(0)[: self.lowrank_k], dim=0)
            low_scores = F.normalize(flat, dim=-1) @ basis.t()
            low_mix = low_scores @ weights
            lowrank = torch.stack([
                low_mix.mean(), low_mix.max(), low_mix.var(unbiased=False), low_mix.abs().mean(),
                weights.max(), weights.min(), weights.var(unbiased=False), (low_mix > 0).float().mean(),
            ])
            lowrank_score = low_mix.mean()
        else:
            lowrank = self._zeros(self.lowrank_dim, device)

        if active["scan"]:
            parent_visual = parent.mean(dim=1)
            parent_var = parent.var(dim=1, unbiased=False).mean(dim=1, keepdim=True).expand(-1, self.patch_dim)
            scan_in = self.scan_proj(torch.cat([parent_visual, parent_var], dim=1)).unsqueeze(0)
            _, h = self.scan_gru(scan_in)
            scan = self.scan_out(h.squeeze(0)).squeeze(0)
        else:
            scan = self._zeros(self.scan_dim, device)
        spike_k = max(1, min(r, int(max(self.spike_ratio, 1e-4) * r)))
        spike_raw = parent_mean.topk(spike_k).values.mean()
        spike_strength = ((spike_raw + 1.0) * 0.5).clamp(0.0, 1.0)

        if not active["hyper"]:
            hyper = self._zeros(self.hyper_dim, device)
        info = {
            "parent_evidence_mean": self._scalar(parent_mean.mean()),
            "parent_evidence_top": self._scalar(parent_mean.max()),
            "spike_strength": self._scalar(spike_strength),
            "cross_scale_resonance": self._scalar(resonance.mean()),
            "cross_scale_discordance": self._scalar(discord.mean()),
            "anchor_coregulation": self._scalar(anchor_co_mean),
            "anchor_entropy": self._scalar(anchor_entropy),
            "prototype_top": self._scalar(proto_top),
            "lowrank_score": self._scalar(lowrank_score),
            "wavelet_abs": self._scalar(wavelet.abs().mean()),
            "wavelet_2d": float(wavelet_2d),
            "scan_abs": self._scalar(scan.abs().mean()),
            "active_hyper": float(active["hyper"]),
            "active_wavelet": float(active["wavelet"]),
            "active_prototype": float(active["prototype"]),
            "active_lowrank": float(active["lowrank"]),
            "active_scan": float(active["scan"]),
        }
        return hyper, wavelet, proto, lowrank, scan, info

    def _semantic_forward(self, features, scale_features):
        image, text, anchor_scales = self._anchors(features)
        device = next(iter(scale_features.values())).device
        if image is None:
            stats = torch.zeros(self.stats_dim - 4, device=device)
            return torch.zeros(1, self.num_classes, device=device), torch.zeros((), device=device), stats, {"has_anchors": 0}
        residual = self._anchor_residual(image, text)
        q, q_agree, novelty, rel_info = self._reliability(image, text, anchor_scales, scale_features)
        scale_stats, scale_bias, scale_p, nulls = [], {}, {}, []
        for scale in SCALE_ORDER:
            stats_s, bias_s, p_s, p_null = self._evidence_for_scale(scale_features[scale], image, text, residual, q, q_agree)
            scale_stats.append(stats_s)
            scale_bias[scale] = bias_s
            scale_p[scale] = p_s
            nulls.append(p_null.mean())
        scale_stats_tensor = torch.cat(scale_stats, dim=0)
        scale_bias_means = torch.stack([scale_bias[s].mean() for s in SCALE_ORDER])
        coverage = torch.tensor(len(set(anchor_scales)) / 4.0, device=device)
        mean_null = torch.stack(nulls).mean()
        reliability_mean = q.mean()
        novelty_mean = novelty.mean()
        mean_uncert = torch.stack([scale_stats[i][7] for i in range(4)]).mean()
        resonance = scale_bias_means.mean() - scale_bias_means.std(unbiased=False)
        discordance = scale_bias_means.std(unbiased=False)
        dominance_40x = scale_bias_means[3] - scale_bias_means.mean()
        agree_20_40 = 1.0 - (scale_bias_means[2] - scale_bias_means[3]).abs()
        base_conf = (reliability_mean * (1.0 - mean_null).clamp(0, 1) * coverage).clamp(0, 1)
        semantic_margin = scale_bias_means.abs().mean().clamp(0, 1)
        pos_frac = (scale_bias_means > 0).float().mean()
        neg_frac = (scale_bias_means < 0).float().mean()
        scale_sign_consistency = torch.maximum(pos_frac, neg_frac).clamp(0, 1)
        event_tops = []
        for scale in SCALE_ORDER:
            values = scale_bias[scale]
            topk = max(1, min(values.numel(), int(max(self.topq, 1e-4) * values.numel())))
            event_tops.append(values.topk(topk).values.mean())
        event_spike = torch.stack(event_tops).mean()
        event_spike_q = ((event_spike + 1.0) * 0.5).clamp(0, 1)
        global_stats = torch.stack([
            reliability_mean, q.std(unbiased=False), novelty_mean, coverage, mean_null,
            mean_uncert, resonance, discordance, dominance_40x, agree_20_40, base_conf,
            semantic_margin, scale_sign_consistency, event_spike_q, pos_frac,
        ])
        hyper, wavelet, proto, lowrank, scan, module_info = self._module_stats(features, scale_bias, scale_p, image, text, residual, q)
        extra = torch.cat([hyper, wavelet, proto, lowrank, scan], dim=0)
        stats_wo_visual = torch.cat([scale_stats_tensor, global_stats, extra], dim=0)
        delta = torch.tanh(self.delta_head(self.sem_mlp(torch.cat([stats_wo_visual, torch.zeros(4, device=device)]).unsqueeze(0)))) * self.residual_clamp
        info = {
            "has_anchors": 1,
            **rel_info,
            **module_info,
            "scale_coverage": self._scalar(coverage),
            "mean_null_mass": self._scalar(mean_null),
            "mean_uncertainty": self._scalar(mean_uncert),
            "q_slide_base": self._scalar(base_conf),
            "semantic_margin": self._scalar(semantic_margin),
            "scale_sign_consistency": self._scalar(scale_sign_consistency),
            "event_spike": self._scalar(event_spike_q),
            "positive_event_ratio": self._scalar(pos_frac),
            "delta_abs_mean_raw": self._scalar(delta.abs().mean()),
        }
        return delta, base_conf, stats_wo_visual, info

    def _apply_signal_ablations(self, reliability, mean_null, semantic_margin, scale_consistency, event_spike):
        mode = f"{self.router_mode} {self.evidence_mode}".lower()

        def has_any(keys):
            return any(key in mode for key in keys)

        if has_any(("no_reliability", "no_image_text_reliability", "drop_reliability")):
            reliability = torch.ones_like(reliability)
        if has_any(("no_null_suppression", "no_null", "drop_null")):
            mean_null = torch.zeros_like(mean_null)
        if has_any(("no_margin", "drop_margin")):
            semantic_margin = torch.ones_like(semantic_margin)
        if has_any(("no_scale_consistency", "no_cross_scale", "no_consistency", "drop_scale")):
            scale_consistency = torch.ones_like(scale_consistency)
        if has_any(("no_spike", "no_sparse_event", "no_event", "drop_event")):
            event_spike = torch.ones_like(event_spike)
        return reliability, mean_null, semantic_margin, scale_consistency, event_spike

    def _gate(self, stats, q_slide, visual_logits):
        prob = torch.softmax(visual_logits.detach(), dim=1)[0, 1]
        visual_unc = (1.0 - (prob - 0.5).abs() * 2.0).clamp(0, 1)
        margin = (prob - 0.5).abs() * 2.0
        extras = torch.stack([visual_unc, margin, prob, q_slide])
        full_stats = torch.cat([stats, extras], dim=0)
        learned = torch.sigmoid(self.gate_head(full_stats.unsqueeze(0))).squeeze()
        floor = min(max(float(self.visual_need_floor), 0.0), 1.0)
        need = floor + (1.0 - floor) * visual_unc.pow(max(self.visual_need_power, 1e-4))

        reliability = stats[32].clamp(0, 1)
        mean_null = stats[36].clamp(0, 1)
        semantic_margin = stats[43].clamp(0, 1)
        scale_consistency = stats[44].clamp(0, 1)
        event_spike = stats[45].clamp(0, 1)

        mode = self.router_mode
        reliability, mean_null, semantic_margin, scale_consistency, event_spike = self._apply_signal_ablations(
            reliability, mean_null, semantic_margin, scale_consistency, event_spike
        )

        semantic_quality = (reliability * (1.0 - mean_null) * semantic_margin * scale_consistency).clamp(0, 1)
        event_quality = (semantic_quality * event_spike).clamp(0, 1)
        easy_protection = (self.hardcase_floor + (1.0 - self.hardcase_floor) * visual_unc.pow(max(self.easy_case_power, 1e-4))).clamp(0, 1)

        if mode in ("visual_only", "none") or self.evidence_mode in ("visual_only", "none"):
            gate = torch.zeros_like(q_slide)
        elif "q_only" in mode:
            gate = q_slide * need
        elif "hardcase" in mode:
            gate = learned * event_quality * easy_protection
        elif "flow" in mode:
            p_noise = visual_unc
            r_noise = (1.0 - semantic_quality).clamp(0, 1) + 1e-4
            gate = learned * (p_noise / (p_noise + r_noise)) * (0.5 + 0.5 * event_spike)
        elif "scan" in mode:
            gate = learned * event_quality * (0.5 + 0.5 * need)
        elif "kan_event" in mode or "kan" in mode:
            gate_inputs = torch.stack([
                q_slide, visual_unc, learned, reliability, semantic_margin, scale_consistency,
                event_spike, mean_null, margin, prob, stats[38].clamp(0, 1), stats[39].clamp(0, 1),
            ]).unsqueeze(0)
            gate = self.kan_gate(gate_inputs).squeeze() * easy_protection
        elif "regime3" in mode or "regime" in mode:
            diffuse = ((1.0 - visual_unc) * (1.0 - event_quality)).clamp(0, 1)
            sparse = (visual_unc * event_quality).clamp(0, 1)
            mixed = (visual_unc * semantic_quality * (1.0 - event_spike)).clamp(0, 1)
            denom = (diffuse + sparse + mixed).clamp_min(1e-6)
            gate = ((sparse + 0.5 * mixed) / denom) * learned
        elif "domain_gate" in mode:
            bias = torch.tensor(float(self.domain_gate_bias), device=visual_logits.device, dtype=visual_logits.dtype)
            if "other" in self.domain_context:
                bias = bias * 1.15
            if "ffpe" in self.domain_context:
                bias = bias * 0.90
            gate = learned * semantic_quality * need * bias
        elif "lite" in mode or "morphoroute" in mode:
            gate = learned * semantic_quality * need
        elif "fixed" in self.evidence_mode:
            gate = q_slide
        elif "kalman" in self.evidence_mode:
            p_noise = visual_unc
            r_noise = (1.0 - q_slide).clamp(0, 1) + 1e-4
            gate = p_noise / (p_noise + r_noise)
        elif "learned" in self.evidence_mode:
            gate = learned
        elif "kan" in self.evidence_mode:
            gate_inputs = torch.stack([
                q_slide, visual_unc, learned, stats[4].clamp(0, 1), stats[10].clamp(0, 1), stats[20].clamp(0, 1),
                stats[32].clamp(0, 1), stats[33].clamp(0, 1), stats[34].clamp(0, 1), stats[35].clamp(0, 1),
                margin, prob,
            ]).unsqueeze(0)
            gate = self.kan_gate(gate_inputs).squeeze()
        else:
            gate = q_slide * need
        if "need" in self.evidence_mode:
            gate = gate * need
        router_info = {
            "semantic_quality": self._scalar(semantic_quality),
            "event_quality": self._scalar(event_quality),
            "semantic_margin_gate": self._scalar(semantic_margin),
            "scale_consistency_gate": self._scalar(scale_consistency),
            "event_spike_gate": self._scalar(event_spike),
            "easy_protection": self._scalar(easy_protection),
        }
        return gate.clamp(0, 1), full_stats, visual_unc, prob, learned, need, router_info

    def _is_v2_mode(self):
        mode = f"{self.router_mode} {self.evidence_mode}".lower()
        return "morphov2" in mode or "v2_" in mode

    def _v2_signals(self, stats, q_slide, visual_logits):
        prob = torch.softmax(visual_logits.detach(), dim=1)[0, 1]
        visual_unc = (1.0 - (prob - 0.5).abs() * 2.0).clamp(0, 1)
        margin = ((prob - 0.5).abs() * 2.0).clamp(0, 1)
        extras = torch.stack([visual_unc, margin, prob, q_slide])
        full_stats = torch.cat([stats, extras], dim=0)
        learned = torch.sigmoid(self.gate_head(full_stats.unsqueeze(0))).squeeze()
        floor = min(max(float(self.visual_need_floor), 0.0), 1.0)
        need = floor + (1.0 - floor) * visual_unc.pow(max(self.visual_need_power, 1e-4))

        reliability = stats[32].clamp(0, 1)
        mean_null = stats[36].clamp(0, 1)
        semantic_margin = stats[43].clamp(0, 1)
        scale_consistency = stats[44].clamp(0, 1)
        event_spike = stats[45].clamp(0, 1)
        reliability, mean_null, semantic_margin, scale_consistency, event_spike = self._apply_signal_ablations(
            reliability, mean_null, semantic_margin, scale_consistency, event_spike
        )
        semantic_quality = (reliability * (1.0 - mean_null) * semantic_margin * scale_consistency).clamp(0, 1)
        event_quality = (semantic_quality * event_spike).clamp(0, 1)
        easy = (self.hardcase_floor + (1.0 - self.hardcase_floor) * visual_unc.pow(max(self.easy_case_power, 1e-4))).clamp(0, 1)
        kalman = (visual_unc / (visual_unc + (1.0 - semantic_quality).clamp(0, 1) + 1e-4)).clamp(0, 1)
        low_scale_event = (stats[1].abs() + stats[9].abs()).mul(0.5).clamp(0, 1)
        high_scale_event = (stats[17].abs() + stats[25].abs()).mul(0.5).clamp(0, 1)
        return {
            "full_stats": full_stats,
            "prob": prob,
            "visual_unc": visual_unc,
            "margin": margin,
            "learned": learned,
            "need": need,
            "reliability": reliability,
            "mean_null": mean_null,
            "semantic_margin": semantic_margin,
            "scale_consistency": scale_consistency,
            "event_spike": event_spike,
            "semantic_quality": semantic_quality,
            "event_quality": event_quality,
            "easy": easy,
            "kalman": kalman,
            "low_scale_event": low_scale_event,
            "high_scale_event": high_scale_event,
            "q_slide": q_slide,
        }

    def _v2_expert_deltas(self, full_stats):
        h = self.sem_mlp(full_stats.unsqueeze(0))
        clamp = self.residual_clamp
        return {
            "residual": torch.tanh(self.v2_residual_head(h)) * clamp,
            "scan": torch.tanh(self.v2_scan_head(h)) * clamp,
            "flow": torch.tanh(self.v2_flow_head(h)) * clamp,
            "kan": torch.tanh(self.v2_kan_head(h)) * clamp,
        }

    def _v2_expert_gates(self, sig):
        mode = self.router_mode.lower()
        z = torch.zeros_like(sig["q_slide"])
        learned = sig["learned"]
        semq = sig["semantic_quality"]
        eventq = sig["event_quality"]
        need = sig["need"]
        easy = sig["easy"]
        kalman = sig["kalman"]
        spike = sig["event_spike"]

        g_res = learned * semq * (0.25 + 0.75 * need)
        g_scan = learned * eventq * (0.50 + 0.50 * need)
        g_flow = learned * kalman * (0.50 + 0.50 * spike)
        kan_inputs = torch.stack([
            sig["q_slide"], sig["visual_unc"], learned, sig["reliability"],
            sig["semantic_margin"], sig["scale_consistency"], spike,
            sig["mean_null"], sig["margin"], sig["prob"],
            sig["low_scale_event"], sig["high_scale_event"],
        ]).unsqueeze(0)
        g_kan = self.kan_gate(kan_inputs).squeeze() * eventq * easy

        if "regime" in mode:
            diffuse = ((1.0 - sig["visual_unc"]) * (1.0 - eventq)).clamp(0, 1)
            sparse = (sig["visual_unc"] * eventq).clamp(0, 1)
            mixed = (sig["visual_unc"] * semq * (1.0 - spike)).clamp(0, 1)
            flow_regime = (sig["visual_unc"] * semq * (0.5 + 0.5 * spike)).clamp(0, 1)
            denom = (diffuse + sparse + mixed + flow_regime).clamp_min(1e-6)
            g_res = g_res * ((mixed + 0.20 * diffuse) / denom)
            g_scan = g_scan * (sparse / denom)
            g_flow = g_flow * (flow_regime / denom)
            g_kan = g_kan * (sparse / denom)

        if "scan_then_flow" in mode:
            g_flow = g_flow * g_scan.clamp(0, 1)
        if "flow_then_scan" in mode:
            g_scan = g_scan * g_flow.clamp(0, 1)
        if "parallel_experts" in mode:
            pass
        if "hardcase_flow_scan" in mode:
            g_res = 0.20 * g_res
            g_scan = g_scan * easy
            g_flow = g_flow * easy
            g_kan = z
        if "hardcase_scan_kan" in mode:
            g_res = 0.10 * g_res
            g_flow = z
            g_scan = g_scan * easy
            g_kan = g_kan * easy
        if "residual_calib_flow" in mode:
            g_scan = z
            g_kan = z
            g_res = g_res * (0.75 + 0.25 * sig["margin"])
        if "residual_calib_scan" in mode:
            g_flow = z
            g_kan = z
            g_res = g_res * (0.75 + 0.25 * sig["margin"])
        if "scale_specific" in mode:
            g_res = g_res * (0.50 + 0.50 * sig["low_scale_event"])
            g_flow = g_flow * (0.35 + 0.65 * sig["low_scale_event"])
            g_scan = g_scan * (0.35 + 0.65 * sig["high_scale_event"])
            g_kan = g_kan * (0.35 + 0.65 * sig["high_scale_event"])
        if "easy_protect_strong" in mode:
            protect = sig["visual_unc"].pow(2.0)
            g_res, g_scan, g_flow, g_kan = [g * protect for g in (g_res, g_scan, g_flow, g_kan)]
        if "null_suppress_strong" in mode:
            suppress = (1.0 - sig["mean_null"]).clamp(0, 1).pow(2.0)
            g_res, g_scan, g_flow, g_kan = [g * suppress for g in (g_res, g_scan, g_flow, g_kan)]
        if "reliability_margin_gate" in mode:
            strict = (sig["reliability"] * sig["semantic_margin"]).clamp(0, 1)
            g_res, g_scan, g_flow, g_kan = [g * strict for g in (g_res, g_scan, g_flow, g_kan)]
        if "spike_consistency_gate" in mode:
            event_strict = (sig["event_spike"] * sig["scale_consistency"]).clamp(0, 1)
            g_scan = g_scan * event_strict
            g_flow = g_flow * (0.50 + 0.50 * event_strict)
            g_kan = g_kan * event_strict
        if "three_way" in mode:
            accept = (eventq * need).clamp(0, 1)
            calibrate = (semq * sig["visual_unc"] * (1.0 - spike)).clamp(0, 1)
            g_res = g_res * calibrate
            g_scan = g_scan * accept
            g_flow = g_flow * (0.50 * accept + 0.50 * calibrate).clamp(0, 1)
            g_kan = g_kan * accept
        if "safe_reject" in mode or "hard_reject" in mode:
            semantic_conf = (
                sig["reliability"]
                * (1.0 - sig["mean_null"]).clamp(0, 1)
                * sig["semantic_margin"]
                * sig["scale_consistency"]
                * (0.50 + 0.50 * spike)
            ).clamp(0, 1)
            tau = 0.35 if "reject035" in mode else 0.45
            reject_gate = torch.sigmoid(12.0 * (semantic_conf - tau))
            g_res, g_scan, g_flow, g_kan = [g * reject_gate for g in (g_res, g_scan, g_flow, g_kan)]
        if "backbone_calibrated" in mode:
            if self.backbone == "clam_sb":
                scale = 0.55
            elif self.backbone == "clam_mb":
                scale = 0.40
            elif self.backbone == "dsmil":
                scale = 0.70
            elif self.backbone in {"transmil", "nystrommil"}:
                scale = 0.80
            else:
                scale = 1.00
            g_res, g_scan, g_flow, g_kan = [g * scale for g in (g_res, g_scan, g_flow, g_kan)]
        if "clam_safe" in mode and self.backbone.startswith("clam"):
            scale = 0.50 if self.backbone == "clam_sb" else 0.35
            g_res, g_scan, g_flow, g_kan = [g * scale for g in (g_res, g_scan, g_flow, g_kan)]
        if "hrd_safe_msi_event_prior" in mode:
            ctx = self.domain_context.lower()
            if "hrd" in ctx:
                g_scan = 0.65 * g_scan
                g_flow = 0.75 * g_flow
                g_res = 1.05 * g_res
            if "msi" in ctx:
                g_scan = 1.15 * g_scan
                g_flow = 1.15 * g_flow
                g_kan = 1.10 * g_kan
            if "other" in ctx:
                g_scan = 1.10 * g_scan
                g_flow = 1.10 * g_flow
            if "ffpe" in ctx:
                g_scan = 0.95 * g_scan
                g_flow = 0.95 * g_flow

        return {
            "residual": g_res.clamp(0, 1),
            "scan": g_scan.clamp(0, 1),
            "flow": g_flow.clamp(0, 1),
            "kan": g_kan.clamp(0, 1),
        }

    def _forward_v2(self, features, label, visual_logits, stats, q_slide, sem_info, visual_info):
        sig = self._v2_signals(stats, q_slide, visual_logits)
        deltas = self._v2_expert_deltas(sig["full_stats"])
        gates = self._v2_expert_gates(sig)
        mode = self.router_mode.lower()
        if "calib" in mode or "calibration" in self.evidence_mode:
            temp = F.softplus(self.temp_head(sig["full_stats"].unsqueeze(0))).squeeze() + 0.5
            visual_used = visual_logits / temp
        else:
            temp = torch.ones((), device=visual_logits.device)
            visual_used = visual_logits
        combined_delta = (
            gates["residual"] * deltas["residual"]
            + gates["scan"] * deltas["scan"]
            + gates["flow"] * deltas["flow"]
            + gates["kan"] * deltas["kan"]
        )
        gated_delta = self.eta_max * combined_delta
        logits = visual_used + gated_delta
        gate_mean = torch.stack([gates[k] for k in ("residual", "scan", "flow", "kan")]).mean()
        aux = self.aux_residual_weight * gated_delta.pow(2).mean() + self.gate_sparsity_weight * gate_mean
        if "noharm" in mode:
            unsafe_shift = sig["margin"] * (1.0 - sig["semantic_quality"]).clamp(0, 1) * gated_delta.abs().mean()
            aux = aux + 5.0 * self.gate_sparsity_weight * unsafe_shift
        if label is not None and self.error_aux_weight > 0:
            target = F.one_hot(label.view(-1), num_classes=self.num_classes).float()
            residual_target = (target - torch.softmax(visual_logits.detach(), dim=1)).clamp(-1, 1)
            aux = aux + self.error_aux_weight * F.smooth_l1_loss(torch.tanh(gated_delta), residual_target)
        self.last_diagnostics = {
            "visual": {"scales": visual_info},
            "semantic": {
                **sem_info,
                "router_mode": 2.0,
                "q_slide": self._scalar(q_slide),
                "visual_uncertainty": self._scalar(sig["visual_unc"]),
                "visual_prob_pos": self._scalar(sig["prob"]),
                "learned_gate": self._scalar(sig["learned"]),
                "need_gate": self._scalar(sig["need"]),
                "semantic_quality": self._scalar(sig["semantic_quality"]),
                "event_quality": self._scalar(sig["event_quality"]),
                "semantic_margin_gate": self._scalar(sig["semantic_margin"]),
                "scale_consistency_gate": self._scalar(sig["scale_consistency"]),
                "event_spike_gate": self._scalar(sig["event_spike"]),
                "mean_null_gate": self._scalar(sig["mean_null"]),
                "low_scale_event": self._scalar(sig["low_scale_event"]),
                "high_scale_event": self._scalar(sig["high_scale_event"]),
                "gate_residual": self._scalar(gates["residual"]),
                "gate_scan": self._scalar(gates["scan"]),
                "gate_flow": self._scalar(gates["flow"]),
                "gate_kan": self._scalar(gates["kan"]),
                "final_gate": self._scalar(gate_mean),
                "temperature": self._scalar(temp),
                "delta_residual_abs": self._scalar((gates["residual"] * deltas["residual"]).abs().mean()),
                "delta_scan_abs": self._scalar((gates["scan"] * deltas["scan"]).abs().mean()),
                "delta_flow_abs": self._scalar((gates["flow"] * deltas["flow"]).abs().mean()),
                "delta_kan_abs": self._scalar((gates["kan"] * deltas["kan"]).abs().mean()),
                "effective_delta_abs_mean": self._scalar(gated_delta.abs().mean()),
            },
            "logit_visual_pos": self._scalar(visual_logits[0, 1]),
            "logit_delta_pos": self._scalar(gated_delta[0, 1]),
            "logit_final_pos": self._scalar(logits[0, 1]),
        }
        return torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0), aux

    def forward(self, features, label=None, inst_level=False):
        self.last_diagnostics = {}
        if not isinstance(features, dict):
            features = {"patch": features}
        if "conch_text" in features and ("random_text" in self.router_mode or "roll_text" in self.router_mode):
            features = dict(features)
            text = features["conch_text"]
            if text.size(-2) > 1:
                if "random_text" in self.router_mode:
                    perm = torch.randperm(text.size(-2), device=text.device)
                    features["conch_text"] = text.index_select(-2, perm)
                else:
                    features["conch_text"] = text.roll(shifts=1, dims=-2)
        if self.public_backbone:
            visual_logits, base_aux, public_info = self._public_visual_forward(features, label)
            scale_features = self._split_scales(features["patch"])
            visual_info = public_info
            if self.evidence_mode in ("visual_only", "none"):
                self.last_diagnostics = {"visual": visual_info, "semantic": {"has_anchors": 0}}
                return visual_logits, base_aux
            delta, q_slide, stats, sem_info = self._semantic_forward(features, scale_features)
            if self._is_v2_mode():
                logits, aux = self._forward_v2(features, label, visual_logits, stats, q_slide, sem_info, visual_info)
                return logits, aux + base_aux
            gate, full_stats, visual_unc, prob, learned, need, router_info = self._gate(stats, q_slide, visual_logits)
            if "calibration" in self.evidence_mode:
                temp = F.softplus(self.temp_head(full_stats.unsqueeze(0))).squeeze() + 0.5
                visual_used = visual_logits / temp
            else:
                temp = torch.ones((), device=visual_logits.device)
                visual_used = visual_logits
            if "spike" in self.evidence_mode:
                spike_strength = torch.tensor(sem_info.get("spike_strength", 0.0), device=visual_logits.device).clamp(0, 1)
                gate = gate * spike_strength
            gated_delta = self.eta_max * gate * delta
            logits = visual_used + gated_delta
            aux = base_aux + self.aux_residual_weight * gated_delta.pow(2).mean() + self.gate_sparsity_weight * gate.mean()
            if label is not None and self.error_aux_weight > 0:
                target = F.one_hot(label.view(-1), num_classes=self.num_classes).float()
                residual_target = (target - torch.softmax(visual_logits.detach(), dim=1)).clamp(-1, 1)
                aux = aux + self.error_aux_weight * F.smooth_l1_loss(torch.tanh(gated_delta), residual_target)
            if label is not None and self.cf_aux_weight > 0 and isinstance(features, dict) and "conch_text" in features:
                cf_features = dict(features)
                cf_features["conch_text"] = features["conch_text"].roll(shifts=1, dims=-2)
                cf_delta, cf_q, cf_stats, _ = self._semantic_forward(cf_features, scale_features)
                cf_gate, *_ = self._gate(cf_stats, cf_q, visual_logits)
                cf_gated = self.eta_max * cf_gate * cf_delta
                stable = (1.0 - q_slide.detach()) * (gated_delta - cf_gated).pow(2).mean()
                aux = aux + self.cf_aux_weight * stable
            self.last_diagnostics = {
                "visual": visual_info,
                "semantic": {
                    **sem_info,
                    **router_info,
                    "router_mode": 0.0,
                    "q_slide": self._scalar(q_slide),
                    "learned_gate": self._scalar(learned),
                    "need_gate": self._scalar(need),
                    "final_gate": self._scalar(gate),
                    "visual_uncertainty": self._scalar(visual_unc),
                    "visual_prob_pos": self._scalar(prob),
                    "temperature": self._scalar(temp),
                    "effective_delta_abs_mean": self._scalar(gated_delta.abs().mean()),
                },
                "logit_visual_pos": self._scalar(visual_logits[0, 1]),
                "logit_delta_pos": self._scalar(gated_delta[0, 1]),
                "logit_final_pos": self._scalar(logits[0, 1]),
            }
            return torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0), aux
        visual_logits, _, scale_features, visual_info = self._visual_forward(features["patch"])
        if self.evidence_mode in ("visual_only", "none"):
            self.last_diagnostics = {"visual": {"scales": visual_info}, "semantic": {"has_anchors": 0}}
            return visual_logits, torch.tensor(0.0, device=visual_logits.device)
        delta, q_slide, stats, sem_info = self._semantic_forward(features, scale_features)
        if self._is_v2_mode():
            return self._forward_v2(features, label, visual_logits, stats, q_slide, sem_info, visual_info)
        gate, full_stats, visual_unc, prob, learned, need, router_info = self._gate(stats, q_slide, visual_logits)
        if "calibration" in self.evidence_mode:
            temp = F.softplus(self.temp_head(full_stats.unsqueeze(0))).squeeze() + 0.5
            visual_used = visual_logits / temp
        else:
            temp = torch.ones((), device=visual_logits.device)
            visual_used = visual_logits
        if "spike" in self.evidence_mode:
            spike_strength = torch.tensor(sem_info.get("spike_strength", 0.0), device=visual_logits.device).clamp(0, 1)
            gate = gate * spike_strength
        gated_delta = self.eta_max * gate * delta
        logits = visual_used + gated_delta
        aux = self.aux_residual_weight * gated_delta.pow(2).mean() + self.gate_sparsity_weight * gate.mean()
        if label is not None and self.error_aux_weight > 0:
            target = F.one_hot(label.view(-1), num_classes=self.num_classes).float()
            residual_target = (target - torch.softmax(visual_logits.detach(), dim=1)).clamp(-1, 1)
            aux = aux + self.error_aux_weight * F.smooth_l1_loss(torch.tanh(gated_delta), residual_target)
        if label is not None and self.cf_aux_weight > 0 and isinstance(features, dict) and "conch_text" in features:
            cf_features = dict(features)
            cf_features["conch_text"] = features["conch_text"].roll(shifts=1, dims=-2)
            cf_delta, cf_q, cf_stats, _ = self._semantic_forward(cf_features, scale_features)
            cf_gate, *_ = self._gate(cf_stats, cf_q, visual_logits)
            cf_gated = self.eta_max * cf_gate * cf_delta
            stable = (1.0 - q_slide.detach()) * (gated_delta - cf_gated).pow(2).mean()
            aux = aux + self.cf_aux_weight * stable
        self.last_diagnostics = {
            "visual": {"scales": visual_info},
            "semantic": {
                **sem_info,
                **router_info,
                "router_mode": 0.0,
                "q_slide": self._scalar(q_slide),
                "learned_gate": self._scalar(learned),
                "need_gate": self._scalar(need),
                "final_gate": self._scalar(gate),
                "visual_uncertainty": self._scalar(visual_unc),
                "visual_prob_pos": self._scalar(prob),
                "temperature": self._scalar(temp),
                "effective_delta_abs_mean": self._scalar(gated_delta.abs().mean()),
            },
            "logit_visual_pos": self._scalar(visual_logits[0, 1]),
            "logit_delta_pos": self._scalar(gated_delta[0, 1]),
            "logit_final_pos": self._scalar(logits[0, 1]),
        }
        return torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0), aux
