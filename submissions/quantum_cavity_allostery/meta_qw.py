"""Unsupervised MPNN Meta-Controller for target-specific hypercube quantum walk schedules.

Implements the blind spin-glass graph feature extractor and 3-layer edge-conditioned MPNN
controller (``MPNNMetaQWController``) that predicts custom ``p``-step phase/mixer schedules
``(gamma_t, beta_t)`` directly from the cavity's frustrated Ising energy landscape ``E(s)``.

Trained 100% unsupervised by minimizing expected spin-glass free energy
``<Psi_p(theta) | Z[E] | Psi_p(theta)> - tau * H(P_theta)`` with zero protein allosteric labels.
Optional weights reside strictly inside gitignored ``.tools/`` (overridable via
``ALLOSTERY_TOOLS_DIR`` or ``QCA_AI1_CHECKPOINT``), falling back deterministically to the
analytical linear ramp schedule when PyTorch or weights are absent in offline CI.
"""

from __future__ import annotations

import math
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

_BaseModule: type = nn.Module if nn is not None else object
_AI1_CACHE: dict[tuple[str, int, int], Any] = {}


def resolve_ai1_checkpoint_path() -> Path:
    """Resolve optional unsupervised AI-1 MPNN Meta-QW checkpoint inside gitignored ``.tools/``."""
    explicit = os.environ.get("QCA_AI1_CHECKPOINT", "").strip()
    if explicit:
        return Path(explicit)
    tools_root = os.environ.get("ALLOSTERY_TOOLS_DIR", "").strip()
    if tools_root:
        return Path(tools_root) / "quantum_cavity_allostery" / "ai1_meta_qw.pt"
    repo_root = Path(__file__).resolve().parent.parent.parent
    return repo_root / ".tools" / "quantum_cavity_allostery" / "ai1_meta_qw.pt"


def default_linear_schedule_np(
    p_steps: int,
    gamma_base: float = 0.60,
    beta_base: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Trained residual base linear schedule used inside ``MPNNMetaQWController.forward``."""
    steps = np.arange(p_steps, dtype=np.float64)
    frac = (steps + 0.5) / float(p_steps)
    gammas = gamma_base * (0.45 + 0.90 * frac)
    betas = beta_base * (1.25 - 0.85 * frac)
    return gammas, betas


def analytical_linear_schedule_np(p_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical linear ramp matching ``_evolve_hypercube_qw_exact`` for offline fallback."""
    s_grid = np.linspace(0.5 / p_steps, 1.0 - 0.5 / p_steps, p_steps, dtype=np.float64)
    gammas = 0.25 + 1.15 * s_grid
    betas = 0.80 * (1.0 - 0.72 * s_grid)
    return gammas, betas


def _walsh_hadamard_spectrum_f64(e_all: np.ndarray, k_bits: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact float64 Fast Walsh-Hadamard decomposition extracting 1-body fields and 2-body couplings."""
    n_states = 1 << k_bits
    e = np.asarray(e_all, dtype=np.float64)
    std = max(float(np.std(e)), 1e-12)
    a = ((e - float(np.mean(e))) / std).copy()

    h = 1
    while h < n_states:
        a = a.reshape(-1, 2, h)
        x = a[:, 0, :].copy()
        y = a[:, 1, :]
        a[:, 0, :] = x + y
        a[:, 1, :] = x - y
        a = a.reshape(n_states)
        h <<= 1
    wh = a / float(n_states)

    idx_all = np.arange(n_states, dtype=np.int64)
    popcount = np.zeros(n_states, dtype=np.int32)
    for b in range(k_bits):
        popcount += ((idx_all >> b) & 1).astype(np.int32)

    wh_sq = wh**2
    total_var = float(np.sum(wh_sq[1:]))
    r2_1b = float(np.sum(wh_sq[popcount == 1]) / total_var) if total_var > 1e-15 else 1.0
    epistasis_gap = max(0.0, 1.0 - r2_1b)

    h_1b = np.array([-wh[1 << k] for k in range(k_bits)], dtype=np.float64)
    j_2b = np.zeros((k_bits, k_bits), dtype=np.float64)
    for i in range(k_bits):
        for j in range(i + 1, k_bits):
            val = float(wh[(1 << i) | (1 << j)])
            j_2b[i, j] = val
            j_2b[j, i] = val
    return h_1b, j_2b, epistasis_gap


def build_spin_graph_features_np(
    e_all: np.ndarray,
    k_bits: int,
    g_flank: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract strictly SE(3)-invariant K-node spin-glass graph features in float64."""
    h_1b, j_2b, epistasis_gap = _walsh_hadamard_spectrum_f64(e_all, k_bits)

    h_norm = h_1b / max(float(np.max(np.abs(h_1b))), 1e-6)
    w_k = np.ones(k_bits, dtype=np.float64)
    kappa_k = np.sqrt(np.maximum(np.sum(j_2b**2, axis=1), 1e-12))
    kappa_k = kappa_k / max(float(np.mean(kappa_k)), 1e-6)
    inv_sqrt_lam = np.ones(k_bits, dtype=np.float64)
    x_nodes = np.stack([h_norm, w_k, kappa_k, inv_sqrt_lam], axis=-1)

    j_norm = j_2b / max(float(np.max(np.abs(j_2b))), 1e-6)
    if g_flank is not None and g_flank.shape == (k_bits, k_bits):
        gf = np.asarray(g_flank, dtype=np.float64)
        gf = gf / max(float(np.max(np.abs(gf))), 1e-6)
    else:
        gf = np.zeros((k_bits, k_bits), dtype=np.float64)
    gc = np.zeros((k_bits, k_bits), dtype=np.float64)
    e_edges = np.stack([j_norm, gf, gc], axis=-1)

    thresh = 0.05 * (float(np.max(np.abs(j_2b))) + 1e-8)
    n_tri = 0
    n_frust = 0
    for i in range(k_bits):
        for j in range(i + 1, k_bits):
            if abs(j_2b[i, j]) < thresh:
                continue
            for m in range(j + 1, k_bits):
                if abs(j_2b[j, m]) < thresh or abs(j_2b[i, m]) < thresh:
                    continue
                n_tri += 1
                if j_2b[i, j] * j_2b[j, m] * j_2b[i, m] < 0.0:
                    n_frust += 1
    phi_frust = float(n_frust / max(n_tri, 1)) if n_tri > 0 else float(epistasis_gap)
    h_over_j = float(np.linalg.norm(h_1b)) / max(float(np.linalg.norm(j_2b)), 1e-6)

    adj = np.abs(j_2b).copy()
    np.fill_diagonal(adj, 0.0)
    deg = adj.sum(axis=1)
    inv_sqrt_d = np.where(deg > 1e-8, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0)
    l_sym = np.eye(k_bits, dtype=np.float64) - (inv_sqrt_d[:, None] * adj * inv_sqrt_d[None, :])
    l_sym = 0.5 * (l_sym + l_sym.T)
    eig_l = np.linalg.eigvalsh(l_sym)
    lambda_2 = float(eig_l[1]) if k_bits >= 2 else 0.0

    u_global = np.array([phi_frust, min(h_over_j, 10.0) / 10.0, lambda_2], dtype=np.float64)
    return x_nodes, e_edges, u_global


class MPNNLayer(_BaseModule):
    """Edge-conditioned message passing layer with gated attention."""

    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.att_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + edge_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.upd_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: Any, e_mat: Any) -> Any:
        k = h.shape[0]
        hi = h[:, None, :].expand(k, k, -1)
        hj = h[None, :, :].expand(k, k, -1)
        cat = torch.cat([hi, hj, e_mat], dim=-1)
        msgs = self.msg_mlp(cat)
        logits = self.att_mlp(cat).squeeze(-1)
        eye_mask = torch.eye(k, device=h.device, dtype=torch.bool)
        logits = logits.masked_fill(eye_mask, -1e9)
        attn = torch.softmax(logits, dim=-1)
        agg = torch.einsum("ij,ijd->id", attn, msgs)
        return self.norm(h + self.upd_mlp(torch.cat([h, agg], dim=-1)))


class MPNNMetaQWController(_BaseModule):
    """L=3 edge-conditioned MPNN predicting target-specific p-step quantum phase schedules."""

    def __init__(
        self,
        node_dim: int = 4,
        edge_dim: int = 3,
        global_dim: int = 3,
        hidden_dim: int = 64,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.node_enc = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList([MPNNLayer(hidden_dim, edge_dim) for _ in range(num_layers)])
        self.pool_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.global_enc = nn.Sequential(
            nn.Linear(hidden_dim * 2 + global_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.sched_head = nn.Sequential(
            nn.Linear(hidden_dim + 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(
        self,
        x_nodes: Any,
        e_edges: Any,
        u_global: Any,
        p_steps: int = 8,
    ) -> tuple[Any, Any]:
        h = self.node_enc(x_nodes)
        for layer in self.layers:
            h = layer(h, e_edges)

        attn_w = torch.softmax(self.pool_gate(h).squeeze(-1), dim=0)
        z_attn = (attn_w[:, None] * h).sum(dim=0)
        z_max = h.max(dim=0).values
        z_g = self.global_enc(torch.cat([z_attn, z_max, u_global], dim=-1))

        dev = x_nodes.device
        dt = x_nodes.dtype
        t_frac = (torch.arange(p_steps, device=dev, dtype=dt) + 0.5) / float(p_steps)
        t_feat = torch.stack([t_frac, torch.sin(math.pi * t_frac), torch.cos(math.pi * t_frac)], dim=-1)
        z_rep = z_g[None, :].expand(p_steps, -1)
        raw = self.sched_head(torch.cat([z_rep, t_feat], dim=-1))
        mod = 1.0 + 0.6 * torch.tanh(raw)

        g_base_np, b_base_np = default_linear_schedule_np(p_steps)
        g_base = torch.tensor(g_base_np, device=dev, dtype=torch.float64)
        b_base = torch.tensor(b_base_np, device=dev, dtype=torch.float64)
        gammas = g_base * mod[:, 0].to(torch.float64)
        betas = b_base * mod[:, 1].to(torch.float64)
        return gammas, betas


def predict_ai1_meta_schedule_with_status(
    e_all: np.ndarray,
    k_bits: int,
    *,
    p_steps: int = 8,
    g_flank: np.ndarray | None = None,
    warn_on_fallback: bool = True,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Predict target-specific ``(gammas, betas, loaded)`` in float64 with explicit fallback telemetry."""
    ckpt_path = resolve_ai1_checkpoint_path()
    if torch is None or not ckpt_path.is_file():
        if warn_on_fallback:
            reason = "PyTorch is unavailable" if torch is None else f"checkpoint not found at {ckpt_path}"
            warnings.warn(
                f"AI-1 Meta-QW falling back to analytical linear ramp ({reason}).",
                UserWarning,
                stacklevel=2,
            )
        g_fb, b_fb = analytical_linear_schedule_np(p_steps)
        return g_fb, b_fb, False

    st = ckpt_path.stat()
    key = (str(ckpt_path.resolve()), int(st.st_mtime_ns), int(st.st_size))
    if key not in _AI1_CACHE:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        state = torch.load(ckpt_path, map_location=dev, weights_only=True)
        model = MPNNMetaQWController().to(device=dev, dtype=torch.float64)
        model.load_state_dict({k: v.to(dtype=torch.float64) for k, v in state.items()})
        model.eval()
        _AI1_CACHE[key] = (model, dev)
    model, dev = _AI1_CACHE[key]

    x_np, e_np, u_np = build_spin_graph_features_np(e_all, k_bits, g_flank=g_flank)
    with torch.no_grad():
        x_t = torch.tensor(x_np, device=dev, dtype=torch.float64)
        e_t = torch.tensor(e_np, device=dev, dtype=torch.float64)
        u_t = torch.tensor(u_np, device=dev, dtype=torch.float64)
        g_t, b_t = model(x_t, e_t, u_t, p_steps=p_steps)
        return g_t.detach().cpu().numpy().astype(np.float64), b_t.detach().cpu().numpy().astype(np.float64), True


def predict_ai1_meta_schedule(
    e_all: np.ndarray,
    k_bits: int,
    *,
    p_steps: int = 8,
    g_flank: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict target-specific ``(gammas, betas)`` in float64 (deterministic fallback in offline CI)."""
    gammas, betas, _ = predict_ai1_meta_schedule_with_status(
        e_all, k_bits, p_steps=p_steps, g_flank=g_flank, warn_on_fallback=True
    )
    return gammas, betas


__all__ = [
    "MPNNLayer",
    "MPNNMetaQWController",
    "analytical_linear_schedule_np",
    "build_spin_graph_features_np",
    "default_linear_schedule_np",
    "predict_ai1_meta_schedule",
    "predict_ai1_meta_schedule_with_status",
    "resolve_ai1_checkpoint_path",
]
