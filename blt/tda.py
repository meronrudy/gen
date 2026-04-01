"""
TDA sidecar — sheaf-theoretic rewrite.

Replaces ad-hoc Betti estimates with:
  - Sheaf Laplacian  (L = δ⁰ᵀ δ⁰)
  - Spectral gap     (λ₁(L))
  - Harmonic projection decomposing sections into consistent + obstruction parts
  - Filtration from CochainComplex for persistent sheaf homology

Legacy online_sketch / bridge_dependence wrappers kept for call-site compat.
"""
from __future__ import annotations

import numpy as np
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .ir import CochainComplex, Section


# ── Sheaf Laplacian ────────────────────────────────────────────────────────────

def sheaf_laplacian(complex: 'CochainComplex') -> np.ndarray:
    """
    L = δ⁰ᵀ δ⁰  (the down-Laplacian on 0-cochains)

    Encodes: how much do sections disagree at their overlaps?

    Replaces: _coactivation_matrix + _betti0_from_adj
    Those measured topology of feature coactivation.
    This measures topology of the sheaf itself — richer signal.

    Spectrum:
      λ = 0 eigenspace  → globally consistent sections (H⁰)
      small λ           → nearly consistent, fragile agreement
      large λ           → strong disagreement at overlaps
      spectral gap      → robustness of global consistency
    """
    sections = list(complex.c0.values())
    n = len(sections)
    if n == 0:
        return np.zeros((0, 0))

    d = sections[0].data.shape[1]  # fiber dimension = d_model
    L = np.zeros((n * d, n * d), dtype=np.float32)

    for i, si in enumerate(sections):
        for j, sj in enumerate(sections):
            if i == j:
                continue
            if not si.base.overlaps(sj.base):
                continue

            # Restriction maps: approximate as identity for now
            # Future: learned linear maps ρᵢⱼ
            Rij = np.eye(d, dtype=np.float32)
            Rji = np.eye(d, dtype=np.float32)

            # L_ii += Rᵢⱼᵀ Rᵢⱼ  (diagonal block)
            L[i*d:(i+1)*d, i*d:(i+1)*d] += Rij.T @ Rij
            # L_ij -= Rᵢⱼᵀ Rⱼᵢ  (off-diagonal block)
            L[i*d:(i+1)*d, j*d:(j+1)*d] -= Rij.T @ Rji

    return L


def spectral_gap(L: np.ndarray) -> float:
    """
    λ₁(L) — smallest nonzero eigenvalue.
    Measures robustness of globally consistent sections.
    Near zero → fragile consistency, near a phase transition.
    Large     → robust, hierarchy is well-structured.

    Replaces: bridge_dependence as primary health metric.
    Bridge-dependence measures what; spectral gap measures why.
    """
    if L.shape[0] == 0:
        return 0.0
    eigenvalues = np.linalg.eigvalsh(L)
    nonzero = eigenvalues[eigenvalues > 1e-6]
    return float(nonzero.min()) if len(nonzero) > 0 else 0.0


def harmonic_projection(
    L: np.ndarray,
    section_vec: np.ndarray,
) -> tuple:
    """
    Decompose a section into harmonic + non-harmonic parts.

    s = s_harmonic + s_obstruction

    s_harmonic    ∈ ker(L) = globally consistent component
    s_obstruction ∈ im(L)  = irreducible disagreement

    Replaces topological_susceptibility with something exact:
    χ = ‖s_obstruction‖ / ‖s‖
    """
    eigenvalues, eigenvectors = np.linalg.eigh(L)
    harmonic_mask = eigenvalues < 1e-6

    # Project onto harmonic subspace
    P_harmonic = eigenvectors[:, harmonic_mask]
    s_harmonic = P_harmonic @ (P_harmonic.T @ section_vec)
    s_obstruction = section_vec - s_harmonic

    susceptibility = (
        np.linalg.norm(s_obstruction) /
        (np.linalg.norm(section_vec) + 1e-9)
    )
    return s_harmonic, s_obstruction, float(susceptibility)


# ── Persistent sheaf homology ──────────────────────────────────────────────────

def filtration_from_complex(
    complex: 'CochainComplex',
    strategy: str = 'coboundary_norm',
) -> List[tuple]:
    """
    Build filtration over the cochain complex.
    Returns list of (eps, event_type, key) sorted by eps.

    This feeds directly into offline_persistence —
    replaces the ad hoc point cloud with the actual sheaf structure.
    """
    events = []
    # 0-simplices: sections appear at eps=0
    for key in complex.c0:
        events.append((0.0, 'vertex', key))
    # 1-simplices: edges appear at their coboundary norm
    sections = list(complex.c0.keys())
    for i, k1 in enumerate(sections):
        for k2 in sections[i + 1:]:
            s1 = complex.c0[k1]
            s2 = complex.c0[k2]
            if s1.base.overlaps(s2.base):
                defect = complex.coboundary(k1, k2)
                events.append((defect, 'edge', (k1, k2)))
    return sorted(events, key=lambda x: x[0])


# ── Offline exact pipeline ─────────────────────────────────────────────────────

def offline_persistence(point_cloud: np.ndarray,
                        maxdim: int = 1) -> dict:
    """
    Compute Vietoris-Rips persistence via ripser.
    point_cloud: (N, d) float32 — e.g. feature decoder vectors.
    Returns dict with 'dgms' (list of birth-death arrays per dim).
    """
    try:
        from ripser import ripser
    except ImportError:
        return {'dgms': [], 'error': 'ripser not installed'}
    result = ripser(point_cloud, maxdim=maxdim)
    return {'dgms': [d.tolist() for d in result['dgms']]}


def persistence_image(dgm: np.ndarray, resolution: int = 20,
                      sigma: float = 0.1) -> np.ndarray:
    """
    Gaussian-smoothed persistence image from a birth-death diagram.
    dgm: (N, 2) float32, rows are (birth, death).
    Returns flattened (resolution*resolution,) float32.
    """
    img = np.zeros((resolution, resolution), dtype=np.float32)
    finite = dgm[np.isfinite(dgm[:, 1])]
    if len(finite) == 0:
        return img.ravel()
    b_min, b_max = finite[:, 0].min(), finite[:, 0].max() + 1e-8
    p_min, p_max = 0.0, (finite[:, 1] - finite[:, 0]).max() + 1e-8
    for birth, death in finite:
        pers = death - birth
        bi = int((birth - b_min) / (b_max - b_min) * (resolution - 1))
        pi = int(pers / p_max * (resolution - 1))
        bi = max(0, min(resolution - 1, bi))
        pi = max(0, min(resolution - 1, pi))
        img[pi, bi] += pers  # weight by persistence
    from scipy.ndimage import gaussian_filter
    img = gaussian_filter(img, sigma=sigma * resolution)
    return img.ravel()


# ── Backward-compatible wrappers ───────────────────────────────────────────────

def online_sketch(codes, n_tokens: int, n_features: int = 512):
    """
    Legacy wrapper. Delegates to stalk consistency.
    TODO: replace call sites with CochainComplex.h0_dimension()
    """
    from .ir import TopoSketch
    pos_mask = codes.value > 0
    neg_mask = codes.value < 0
    pos_fids = set(codes.feature_id[pos_mask].tolist())
    neg_fids = set(codes.feature_id[neg_mask].tolist())
    return TopoSketch(
        hook=codes.hook, layer=codes.layer, block=codes.block,
        b0_pos=len(pos_fids),
        b0_neg=len(neg_fids),
        b0_cancel=len(pos_fids & neg_fids),
    )


def bridge_dependence(bridge_mass: float, total_mass: float) -> float:
    """
    Legacy metric. Sheaf-theoretic replacement:
    use spectral_gap(sheaf_laplacian(complex)) instead.
    Bridge-dependence → becomes: fraction of H⁰ dimension
    attributable to bridge (attention) sections.
    """
    if total_mass < 1e-9:
        return 0.0
    return bridge_mass / total_mass


def topological_susceptibility(
    sketches_baseline: list,
    sketches_intervened: list,
    epsilon_weights: Optional[list] = None,
) -> float:
    """
    Legacy metric. χ ≈ Σ_ε d(Topo(ε,α), Topo(ε,0)) — L1 on Betti-0 vectors.
    Production replacement: use harmonic_projection χ from CochainComplex.
    """
    if epsilon_weights is None:
        epsilon_weights = [1.0] * len(sketches_baseline)
    chi = 0.0
    for sk_b, sk_i, w in zip(sketches_baseline, sketches_intervened,
                              epsilon_weights):
        d_pos = abs(sk_i.b0_pos - sk_b.b0_pos)
        d_neg = abs(sk_i.b0_neg - sk_b.b0_neg)
        chi += w * (d_pos + d_neg)
    return chi
