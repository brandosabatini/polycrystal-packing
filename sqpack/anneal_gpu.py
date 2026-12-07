"""Batched overlap annealing on GPU (PyTorch), "parallel tempering lite".

B replicas of the same puzzle are relaxed at a fixed target side L under the
soft SAT-overlap energy of soft.py, with Langevin noise whose temperature is
annealed to zero.  Replicas with the lowest energy are polished on the CPU
(L-BFGS in soft.relax) and validated; a replica at zero energy is a valid
packing at side L.  An outer bisection on L finds the smallest side reached.
Works on CPU too (slowly); on a Kaggle T4/P100 thousands of replicas run at once.
"""
from __future__ import annotations

import math

import numpy as np
import torch


def energy(x, y, t, L, cut2=2.0):
    """x,y,t: (B,n). Returns per-replica energy (B,)."""
    dx = x[:, None, :] - x[:, :, None]          # dx[b,i,j] = x_j - x_i
    dy = y[:, None, :] - y[:, :, None]
    n = x.shape[1]
    iu = torch.triu_indices(n, n, 1, device=x.device)
    dx = dx[:, iu[0], iu[1]]; dy = dy[:, iu[0], iu[1]]
    ti = t[:, iu[0]]; tj = t[:, iu[1]]
    close = (dx * dx + dy * dy) < cut2
    D = tj - ti
    h = 0.5 * (torch.abs(torch.cos(D)) + torch.abs(torch.sin(D)))
    ci, si, cj, sj = torch.cos(ti), torch.sin(ti), torch.cos(tj), torch.sin(tj)
    ov = torch.stack([
        0.5 + h - torch.abs(dx * ci + dy * si),
        0.5 + h - torch.abs(-dx * si + dy * ci),
        0.5 + h - torch.abs(dx * cj + dy * sj),
        0.5 + h - torch.abs(-dx * sj + dy * cj)], 0).amin(0)
    pen = torch.where(close, torch.clamp(ov, min=0.0), torch.zeros_like(ov))
    E = (pen * pen).sum(1)
    e = 0.5 * (torch.abs(torch.cos(t)) + torch.abs(torch.sin(t)))
    for p in (x, y):
        E = E + (torch.clamp(e - p, min=0) ** 2 + torch.clamp(p + e - L, min=0) ** 2).sum(1)
    return E


def anneal(x0, y0, t0, L, B=256, steps=3000, lr=0.01, T0=3e-3, pos_noise=0.05, ang_noise=0.2,
           seed=0, device=None):
    """x0,y0,t0: (n,) seed packing (any side; rescaled into L). Returns (E[B], x, y, t) numpy."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = len(x0)
    sx = (np.asarray(x0) - np.mean(x0)) * (L - 1) / max(np.ptp(x0), 1e-9) + L / 2
    sy = (np.asarray(y0) - np.mean(y0)) * (L - 1) / max(np.ptp(y0), 1e-9) + L / 2
    base = torch.tensor(np.stack([sx, sy, np.asarray(t0, float)]), dtype=torch.float64)
    noise = torch.randn((B, 3, n), generator=g, dtype=torch.float64)
    scale = torch.tensor([pos_noise, pos_noise, ang_noise], dtype=torch.float64)[None, :, None]
    frac = torch.linspace(0, 1, B, dtype=torch.float64)[:, None, None]  # replica-dependent noise level
    P = (base[None] + noise * scale * frac).to(dev).requires_grad_(True)
    opt = torch.optim.Adam([P], lr=lr)
    for s in range(steps):
        opt.zero_grad()
        E = energy(P[:, 0], P[:, 1], P[:, 2], L)
        E.sum().backward()
        opt.step()
        T = T0 * max(0.0, 1 - s / (0.7 * steps)) ** 2
        if T > 0:
            with torch.no_grad():
                P.add_(torch.randn_like(P) * math.sqrt(T) * torch.tensor([1.0, 1.0, 2.0], device=dev, dtype=P.dtype)[None, :, None])
        if s > steps // 2:
            for gr in opt.param_groups:
                gr["lr"] = lr * (1 - (s - steps // 2) / (steps - steps // 2)) + 1e-4
    with torch.no_grad():
        E = energy(P[:, 0], P[:, 1], P[:, 2], L)
    P = P.detach().cpu().numpy()
    return E.cpu().numpy(), P[:, 0], P[:, 1], P[:, 2]
