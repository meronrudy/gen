"""
Assurance metrics — cohomological rewrite.

Replaces bridge_dependence_curve + susceptibility_surface with a unified
cohomological_health report derived from the CochainComplex.

Legacy curve/surface functions are kept as wrappers for call-site compat.
"""
from __future__ import annotations

import numpy as np
from typing import List

from .ir import CochainComplex
from .tda import (
    sheaf_laplacian,
    spectral_gap,
    harmonic_projection,
    bridge_dependence,
    topological_susceptibility,
)


# ── Primary cohomological health report ───────────────────────────────────────

def cohomological_health(complex: CochainComplex) -> dict:
    """
    Single unified health report replacing both
    bridge_dependence_curve and susceptibility_surface.

    Returns:
      h0                → number of globally consistent section spaces
      h1_count          → number of topological obstructions
      h1_generators     → top-5 obstruction loops by holonomy magnitude
      spectral_gap      → robustness of consistency (λ₁ of sheaf Laplacian)
      susceptibility    → fraction of mean activation in obstruction space
      bridge_h0_fraction→ fraction of H⁰ from attention bridges
                          (replaces bridge_dependence)
    """
    L   = sheaf_laplacian(complex)
    gap = spectral_gap(L)
    h0  = complex.h0_dimension()
    h1  = complex.h1_generators()

    total_sections = list(complex.c0.values())

    # Fraction of consistent stalks that contain at least one bridge section
    bridge_h0 = sum(
        1 for stalk in complex.stalks.values()
        if any(s.is_bridge for s in stalk.sections)
        and stalk.consistency_defect() < 1e-3
    )

    # Susceptibility: project mean section vector onto obstruction space
    if len(total_sections) > 0 and L.shape[0] > 0:
        n = len(total_sections)
        d = total_sections[0].data.shape[1]
        sec_vec = np.zeros(n * d, dtype=np.float32)
        for i, s in enumerate(total_sections):
            sec_vec[i*d:(i+1)*d] = s.data.mean(axis=0).astype(np.float32)
        _, _, chi = harmonic_projection(L, sec_vec)
    else:
        chi = 0.0

    return {
        'h0':                 h0,
        'h1_count':           len(h1),
        'h1_generators':      h1[:5],   # top 5 by holonomy magnitude
        'spectral_gap':       gap,
        'susceptibility':     chi,
        'bridge_h0_fraction': bridge_h0 / max(h0, 1),
    }


# ── Legacy wrappers ────────────────────────────────────────────────────────────
# These preserve the old API so existing call sites keep working.
# New code should call cohomological_health() directly.

def bridge_dependence_curve(
    complexes_by_alpha: dict,                    # {alpha: CochainComplex}
    bridge_hooks: tuple = ('post-attention',),
) -> dict:
    """
    For each alpha, compute bridge_dependence as fraction of total
    sparse code mass originating from bridge hook points.
    Returns {'alphas': [...], 'bd': [...]}.

    Old signature accepted {alpha: TraceStore}; now accepts
    {alpha: CochainComplex} (TraceStore = CochainComplex alias).
    """
    alphas, bds = [], []
    for alpha, complex in sorted(complexes_by_alpha.items()):
        total  = 0.0
        bridge = 0.0
        for section in complex.c0.values():
            codes = section.sparse
            if codes is None:
                continue
            mass = float(np.abs(codes.value).sum())
            total += mass
            if codes.hook in bridge_hooks:
                bridge += mass
        alphas.append(alpha)
        bds.append(bridge_dependence(bridge, total))
    return {'alphas': alphas, 'bd': bds}


def susceptibility_surface(
    sketches_by_eps_alpha: dict,    # {(eps, alpha): List[TopoSketch]}
    baseline_alpha: float = 0.0,
) -> dict:
    """
    χ surface over (ε, α) grid using legacy TopoSketch objects.
    Returns {'eps': [...], 'alphas': [...], 'chi': [[...]]}.

    For new code, use cohomological_health()['susceptibility'] instead.
    """
    eps_vals   = sorted({k[0] for k in sketches_by_eps_alpha})
    alpha_vals = sorted({k[1] for k in sketches_by_eps_alpha
                         if k[1] != baseline_alpha})
    chi_grid = []
    for eps in eps_vals:
        row  = []
        base = sketches_by_eps_alpha.get((eps, baseline_alpha), [])
        for alpha in alpha_vals:
            interv = sketches_by_eps_alpha.get((eps, alpha), [])
            chi    = topological_susceptibility(base, interv)
            row.append(chi)
        chi_grid.append(row)
    return {'eps': eps_vals, 'alphas': alpha_vals, 'chi': chi_grid}
