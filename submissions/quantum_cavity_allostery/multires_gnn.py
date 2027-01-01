"""Resolution-native (R1 / R2 / R3) O(3)-equivariant GVP-GNN allosteric prior.

Strictly adheres to Protocol v3.5 resolution guardrails:
  - Tier R1 / R2: uses C-alpha + C-beta + sequence geometry.
  - Tier R3: uses C-alpha coordinates and amino-acid sequence ONLY (zero reads of
    ``heavy_atoms_by_idx``, ``cb_coords``, or ``rsasa_array``).

External learned checkpoints live exclusively inside gitignored ``.tools/``
(overridable via ``ALLOSTERY_TOOLS_DIR`` or ``QCA_AI3_CHECKPOINT``). When PyTorch
or the optional checkpoint is absent (e.g., offline CI), callers fall back cleanly
to a deterministic SE(3)-invariant geometric crevice prior.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

if not __package__:
    _sub_root = str(Path(__file__).resolve().parent.parent)
    if _sub_root not in sys.path:
        sys.path.insert(0, _sub_root)
    from quantum_cavity_allostery.pocket_cavity import normalize_aa3
else:
    from .pocket_cavity import normalize_aa3

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

AA3_ORDER: tuple[str, ...] = (
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
)
AA3_TO_IDX: dict[str, int] = {aa: i for i, aa in enumerate(AA3_ORDER)}

# [Kyte-Doolittle hydropathy/4.5, charge, aromatic, polar, volume_norm, flexibility]
AA_PHYS_TABLE: dict[str, tuple[float, float, float, float, float, float]] = {
    "ALA": (0.40, 0.0, 0.0, 0.0, 0.25, 0.36),
    "ARG": (-1.00, 1.0, 0.0, 1.0, 0.85, 0.53),
    "ASN": (-0.78, 0.0, 0.0, 1.0, 0.52, 0.46),
    "ASP": (-0.78, -1.0, 0.0, 1.0, 0.48, 0.51),
    "CYS": (0.56, 0.0, 0.0, 0.2, 0.42, 0.35),
    "GLN": (-0.78, 0.0, 0.0, 1.0, 0.65, 0.49),
    "GLU": (-0.78, -1.0, 0.0, 1.0, 0.61, 0.50),
    "GLY": (-0.09, 0.0, 0.0, 0.0, 0.08, 0.54),
    "HIS": (-0.71, 0.5, 1.0, 1.0, 0.68, 0.32),
    "ILE": (1.00, 0.0, 0.0, 0.0, 0.72, 0.46),
    "LEU": (0.84, 0.0, 0.0, 0.0, 0.72, 0.37),
    "LYS": (-0.87, 1.0, 0.0, 1.0, 0.76, 0.47),
    "MET": (0.42, 0.0, 0.0, 0.0, 0.70, 0.30),
    "PHE": (0.62, 0.0, 1.0, 0.0, 0.84, 0.31),
    "PRO": (-0.36, 0.0, 0.0, 0.0, 0.48, 0.51),
    "SER": (-0.18, 0.0, 0.0, 1.0, 0.32, 0.51),
    "THR": (-0.16, 0.0, 0.0, 1.0, 0.46, 0.44),
    "TRP": (-0.20, 0.0, 1.0, 0.3, 1.00, 0.31),
    "TYR": (-0.29, 0.0, 1.0, 0.7, 0.86, 0.42),
    "VAL": (0.93, 0.0, 0.0, 0.0, 0.58, 0.39),
}


def resolve_ai3_checkpoint_path() -> Path:
    """Resolve optional Strict-L0 AI-3 checkpoint inside gitignored ``.tools/``."""
    explicit = os.environ.get("QCA_AI3_CHECKPOINT", "").strip()
    if explicit:
        return Path(explicit)
    tools_root = os.environ.get("ALLOSTERY_TOOLS_DIR", "").strip()
    if tools_root:
        return Path(tools_root) / "quantum_cavity_allostery" / "ai3_multires_strict_l0.pt"
    repo_root = Path(__file__).resolve().parent.parent.parent
    return repo_root / ".tools" / "quantum_cavity_allostery" / "ai3_multires_strict_l0.pt"


def compute_ca_only_local_vectors(
    ca_coords: np.ndarray,
    chains: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute 4 strictly SO(3)-equivariant local unit vectors per residue from C-alpha ONLY.

    Returns ``(v_bisect, v_prev, v_next, v_tan)``, each of shape ``(N, 3)``.
    Respects chain breaks (``chains[i] != chains[i - 1]`` or ``d_ca > 4.8 A``).
    """
    n = ca_coords.shape[0]
    v_prev = np.zeros((n, 3), dtype=np.float64)
    v_next = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        if i > 0 and (chains is None or chains[i] == chains[i - 1]):
            dv = ca_coords[i - 1] - ca_coords[i]
            dn = float(np.linalg.norm(dv))
            if 1e-6 < dn <= 4.8:
                v_prev[i] = dv / dn
        if i + 1 < n and (chains is None or chains[i] == chains[i + 1]):
            dv = ca_coords[i + 1] - ca_coords[i]
            dn = float(np.linalg.norm(dv))
            if 1e-6 < dn <= 4.8:
                v_next[i] = dv / dn

    v_tan = v_next - v_prev
    tn = np.linalg.norm(v_tan, axis=1, keepdims=True)
    v_tan = np.where(tn > 1e-6, v_tan / np.maximum(tn, 1e-6), 0.0)

    v_bis = -(v_prev + v_next)
    bn = np.linalg.norm(v_bis, axis=1, keepdims=True)
    v_bis = np.where(bn > 1e-6, v_bis / np.maximum(bn, 1e-6), 0.0)
    return v_bis, v_prev, v_next, v_tan


def extract_multires_blind_features(
    ca_coords: np.ndarray,
    res_names: list[str],
    chains: list[str] | None = None,
    cb_coords: np.ndarray | None = None,
    k_nn: int = 16,
    device: Any = None,
    dtype: Any = None,
) -> dict[str, Any]:
    """Extract 100% SE(3)-invariant scalar + SO(3)-equivariant vector features."""
    if torch is None:
        raise RuntimeError("PyTorch is required for extract_multires_blind_features.")
    dev = device or torch.device("cpu")
    dtype = dtype or torch.float32
    ca = np.asarray(ca_coords, dtype=np.float64)
    n = ca.shape[0]
    if n == 0:
        raise ValueError("Empty residue coordinates.")

    norm_names = [normalize_aa3(r) for r in res_names]
    aa_idx = np.array([AA3_TO_IDX.get(r, 20) for r in norm_names], dtype=np.int64)
    aa_props = np.array(
        [AA_PHYS_TABLE.get(r, (0.0, 0.0, 0.0, 0.0, 0.5, 0.4)) for r in norm_names],
        dtype=np.float64,
    )

    diff = ca[:, None, :] - ca[None, :, :]
    dmat = np.linalg.norm(diff, axis=-1)

    v_bis, v_prev, v_next, v_tan = compute_ca_only_local_vectors(ca, chains=chains)
    if cb_coords is not None:
        cb = np.asarray(cb_coords, dtype=np.float64)
        v_cb = cb - ca
        cbn = np.linalg.norm(v_cb, axis=1, keepdims=True)
        v_cb = np.where(cbn > 1e-4, v_cb / np.maximum(cbn, 1e-6), v_bis)
        has_cb = 1.0
    else:
        v_cb = v_bis
        has_cb = 0.0

    node_v = np.stack([v_cb, v_prev, v_next, v_tan], axis=1)

    n_8 = np.sum((dmat > 0.0) & (dmat <= 8.0), axis=1).astype(np.float64)
    n_10 = np.sum((dmat > 0.0) & (dmat <= 10.0), axis=1).astype(np.float64)
    n_12 = np.sum((dmat > 0.0) & (dmat <= 12.0), axis=1).astype(np.float64)
    n_16 = np.sum((dmat > 0.0) & (dmat <= 16.0), axis=1).astype(np.float64)

    mask12 = (dmat > 1e-6) & (dmat <= 12.0)
    unit_ij = -diff / np.maximum(dmat[:, :, None], 1e-6)
    dots = np.einsum("ijd,id->ij", unit_ij, v_cb)
    hse_up = np.sum(mask12 & (dots >= 0.0), axis=1).astype(np.float64)
    hse_dn = np.sum(mask12 & (dots < 0.0), axis=1).astype(np.float64)
    crevice_ratio = (hse_up + 1.0) / (hse_dn + 2.0)

    w_12 = np.where(mask12, np.exp(-0.5 * (dmat / 8.0) ** 2), 0.0)
    w_sum = np.maximum(w_12.sum(axis=1, keepdims=True), 1e-8)
    mean_dir = np.einsum("ij,ijd->id", w_12, unit_ij) / w_sum
    asym = np.linalg.norm(mean_dir, axis=1)
    concavity = (n_12 / 30.0) * np.exp(-(((asym - 0.42) / 0.25) ** 2))

    com = ca.mean(axis=0, keepdims=True)
    r_com = np.linalg.norm(ca - com, axis=1)
    r_com_norm = r_com / max(float(np.max(r_com)), 1.0)

    w_7 = np.exp(-0.5 * (dmat / 7.0) ** 2)
    w_7_sum = np.maximum(w_7.sum(axis=1), 1e-8)
    hyd_patch = (w_7 @ aa_props[:, 0]) / w_7_sum
    chg_patch = (w_7 @ np.abs(aa_props[:, 1])) / w_7_sum
    aro_patch = (w_7 @ aa_props[:, 2]) / w_7_sum
    pol_patch = (w_7 @ aa_props[:, 3]) / w_7_sum

    bend_cos = np.einsum("id,id->i", v_prev, v_next)

    w_ohm = np.where((dmat > 0.0) & (dmat <= 10.0), np.exp(-((dmat / 6.5) ** 2)), 0.0)
    deg_ohm = w_ohm.sum(axis=1)
    deg_ohm_norm = deg_ohm / max(float(np.max(deg_ohm)), 1e-8)
    deg2 = w_ohm @ deg_ohm_norm
    deg2_norm = deg2 / max(float(np.max(deg2)), 1e-8)

    node_s = np.concatenate(
        [
            aa_props,
            np.stack(
                [
                    n_8 / 15.0,
                    n_10 / 25.0,
                    n_12 / 38.0,
                    n_16 / 75.0,
                    hse_up / 20.0,
                    hse_dn / 20.0,
                    crevice_ratio,
                    asym,
                    concavity,
                    r_com_norm,
                    hyd_patch,
                    chg_patch,
                    aro_patch,
                    pol_patch,
                    bend_cos,
                    deg_ohm_norm,
                    deg2_norm,
                    np.full(n, has_cb, dtype=np.float64),
                ],
                axis=-1,
            ),
        ],
        axis=-1,
    )

    k_eff = min(k_nn, max(n - 1, 1))
    d_inf = dmat.copy()
    np.fill_diagonal(d_inf, 1e9)
    nbr_idx = np.argsort(d_inf, axis=1, kind="mergesort")[:, :k_eff]

    rel = ca[nbr_idx] - ca[:, None, :]
    d_edge = np.linalg.norm(rel, axis=-1, keepdims=True)
    edge_v = (rel / np.maximum(d_edge, 1e-6))[:, :, None, :]

    rbf_centers = np.linspace(3.0, 16.0, 7, dtype=np.float64)
    rbf = np.exp(-0.5 * ((d_edge - rbf_centers[None, None, :]) / 2.2) ** 2)
    if chains is not None:
        ch_arr = np.asarray(chains)
        same_ch = (ch_arr[:, None] == ch_arr[nbr_idx]).astype(np.float64)
        raw_sep = np.abs(np.arange(n)[:, None] - nbr_idx).astype(np.float64)
        seq_feat = np.where(same_ch > 0.5, np.log1p(raw_sep) / 5.0, 1.2)[:, :, None]
        inter_ch = (1.0 - same_ch)[:, :, None]
    else:
        raw_sep = np.abs(np.arange(n)[:, None] - nbr_idx).astype(np.float64)
        seq_feat = (np.log1p(raw_sep) / 5.0)[:, :, None]
        inter_ch = np.zeros_like(seq_feat)

    edge_s = np.concatenate([rbf, seq_feat, inter_ch], axis=-1)

    return {
        "aa_idx": torch.tensor(aa_idx, device=dev, dtype=torch.long),
        "aa_props": torch.tensor(aa_props, device=dev, dtype=dtype),
        "node_s": torch.tensor(node_s, device=dev, dtype=dtype),
        "node_v": torch.tensor(node_v, device=dev, dtype=dtype),
        "nbr_idx": torch.tensor(nbr_idx, device=dev, dtype=torch.long),
        "edge_s": torch.tensor(edge_s, device=dev, dtype=dtype),
        "edge_v": torch.tensor(edge_v, device=dev, dtype=dtype),
        "concavity_np": concavity,
        "hyd_patch_np": hyd_patch,
        "aro_patch_np": aro_patch,
        "asym_np": asym,
        "n12_np": n_12,
    }


_BaseModule: type = nn.Module if nn is not None else object


class GVPBlock(_BaseModule):
    """Exact O(3)-equivariant Geometric Vector Perceptron block."""

    def __init__(self, in_s: int, in_v: int, out_s: int, out_v: int) -> None:
        super().__init__()
        self.in_v = in_v
        self.out_v = out_v
        h_v = max(in_v, out_v)
        self.wh = nn.Linear(in_v, h_v, bias=False) if in_v > 0 else None
        self.ws = nn.Linear(in_s + h_v, out_s)
        self.wv = nn.Linear(h_v, out_v, bias=False) if (in_v > 0 and out_v > 0) else None
        self.wg = nn.Linear(out_s, out_v) if out_v > 0 else None

    def forward(self, s: Any, v: Any) -> tuple[Any, Any]:
        if self.in_v > 0 and self.wh is not None:
            vh = self.wh(v.transpose(-1, -2)).transpose(-1, -2)
            vn = torch.sqrt(torch.clamp((vh**2).sum(dim=-1), min=1e-12))
            s_cat = torch.cat([s, vn], dim=-1)
        else:
            vh = None
            s_cat = s

        s_out = F.silu(self.ws(s_cat))
        if self.out_v > 0 and vh is not None and self.wv is not None and self.wg is not None:
            v_mu = self.wv(vh.transpose(-1, -2)).transpose(-1, -2)
            gate = torch.sigmoid(self.wg(s_out)).unsqueeze(-1)
            v_out = gate * v_mu
        else:
            v_out = v.new_zeros((*s.shape[:-1], self.out_v, 3))
        return s_out, v_out


class GVPMessageLayer(_BaseModule):
    """3D k-NN GVP-GNN message passing layer."""

    def __init__(self, s_dim: int, v_dim: int, edge_s_dim: int = 9) -> None:
        super().__init__()
        self.msg_gvp = GVPBlock(2 * s_dim + edge_s_dim, 2 * v_dim + 1, s_dim, v_dim)
        self.upd_gvp = GVPBlock(2 * s_dim, 2 * v_dim, s_dim, v_dim)
        self.s_norm = nn.LayerNorm(s_dim)

    def forward(self, s: Any, v: Any, nbr_idx: Any, edge_s: Any, edge_v: Any) -> tuple[Any, Any]:
        n, k_nn = nbr_idx.shape
        si = s[:, None, :].expand(n, k_nn, -1)
        sj = s[nbr_idx]
        vi = v[:, None, :, :].expand(n, k_nn, -1, -1)
        vj = v[nbr_idx]
        ms, mv = self.msg_gvp(
            torch.cat([si, sj, edge_s], dim=-1),
            torch.cat([vi, vj, edge_v], dim=-2),
        )
        ds, dv = self.upd_gvp(
            torch.cat([s, ms.mean(dim=1)], dim=-1),
            torch.cat([v, mv.mean(dim=1)], dim=-2),
        )
        return self.s_norm(s + ds), v + 0.3 * dv


class GVPAlloMultiResNet(_BaseModule):
    """Multi-resolution (R1/R2/R3) O(3)-equivariant GVP-GNN + sequence encoder."""

    def __init__(
        self,
        node_s_in: int = 24,
        node_v_in: int = 4,
        edge_s_in: int = 9,
        hidden_s: int = 64,
        hidden_v: int = 8,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.aa_emb = nn.Embedding(21, hidden_s)
        self.prop_proj = nn.Linear(6, hidden_s)
        self.conv1 = nn.Conv1d(hidden_s, hidden_s, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(hidden_s, hidden_s, kernel_size=5, padding=4, dilation=2)
        self.seq_norm = nn.LayerNorm(hidden_s)

        self.in_gvp = GVPBlock(node_s_in + hidden_s, node_v_in, hidden_s, hidden_v)
        self.layers = nn.ModuleList(
            [GVPMessageLayer(hidden_s, hidden_v, edge_s_dim=edge_s_in) for _ in range(num_layers)]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_s, hidden_s // 2),
            nn.SiLU(),
            nn.Linear(hidden_s // 2, 1),
        )

    def forward(self, feat: dict[str, Any]) -> Any:
        x = self.aa_emb(feat["aa_idx"].clamp(0, 20)) + self.prop_proj(feat["aa_props"])
        xt = x.T.unsqueeze(0)
        h_seq = self.seq_norm(x + F.silu(self.conv1(xt)).squeeze(0).T + F.silu(self.conv2(xt)).squeeze(0).T)

        s, v = self.in_gvp(torch.cat([feat["node_s"], h_seq], dim=-1), feat["node_v"])
        for layer in self.layers:
            s, v = layer(s, v, feat["nbr_idx"], feat["edge_s"], feat["edge_v"])
        return self.head(s).squeeze(-1)


__all__ = [
    "AA3_ORDER",
    "AA3_TO_IDX",
    "AA_PHYS_TABLE",
    "GVPAlloMultiResNet",
    "GVPBlock",
    "GVPMessageLayer",
    "compute_ca_only_local_vectors",
    "extract_multires_blind_features",
    "resolve_ai3_checkpoint_path",
]
