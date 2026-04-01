"""
BLT Intermediate Representation — sheaf-theoretic rewrite.

The model's layer structure is a sheaf:
  - Open sets   = hook windows (overlapping in 3:1 blocks)
  - Fibers      = activation vector spaces R^(T × d_model)
  - Sections    = specific activation tensors ∈ F(Uᵢ)
  - CochainComplex replaces TraceStore with algebraic structure (δ operators)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


# ── Base space: the hook topology ─────────────────────────────────────────────
# Open sets = hook windows (overlapping by design in 3:1 blocks)
# Uᵢ = (layer_range, hook_name) — contiguous activation region

@dataclass
class OpenSet:
    """
    One open set in the cover of the model's computation graph.
    In a 3:1 block: post-D1, post-D2, post-D3 overlap sequentially.
    post-attention is the bridge — overlaps with all three.
    """
    layer_start: int
    layer_end:   int
    hook:        str
    block:       int

    def overlaps(self, other: 'OpenSet') -> bool:
        """Two open sets overlap if they share layers and are adjacent hooks."""
        layer_overlap = not (
            self.layer_end < other.layer_start or
            other.layer_end < self.layer_start
        )
        return layer_overlap and self.block == other.block


# ── Fiber: the local section space ────────────────────────────────────────────
# Over each open set, the fiber is the activation vector space.
# Section = a specific activation tensor ∈ F(Uᵢ)

@dataclass
class Section:
    """
    A local section of the activation sheaf over one open set.

    Replaces: RecurrentTransportUpdate, SoftmaxBridge, BlockOutput
    Those were special cases — this is the general form.

    Sheaf structure:
      base   = OpenSet (where)
      fiber  = R^(T × d_model) (what space)
      data   = actual activation values (which element)
    """
    base:      OpenSet
    data:      np.ndarray          # (T, d_model) float16
    is_bridge: bool = False        # True for post-attention
    # Sparse representation — CLT compatible
    sparse: Optional['SparseCodes'] = None

    def restrict(self, sub_open_set: OpenSet) -> 'Section':
        """
        Restriction map ρ_{U,V}: F(U) → F(V) for V ⊆ U.
        This is the fundamental sheaf operation.
        Currently: identity on shared tokens/dimensions.
        Future: learned linear restriction map.
        """
        return Section(base=sub_open_set, data=self.data.copy())


# ── Stalk: fiber at a point ────────────────────────────────────────────────────

@dataclass
class Stalk:
    """
    F_x = colimit of F(U) over all U containing x.
    Here x = (layer, token_position).
    Stalk = all sections that 'see' this point.

    This is where holonomy is measured —
    do all sections agree at their shared stalk?
    """
    layer:    int
    token:    int
    sections: List[Section] = field(default_factory=list)

    def consistency_defect(self) -> float:
        """
        ‖s₁|ₓ - s₂|ₓ‖ over all pairs of sections at this stalk.
        Zero iff the sheaf glues perfectly at x.
        PSL soft_defect is an approximation of this.
        """
        if len(self.sections) < 2:
            return 0.0
        defects = []
        for i, s1 in enumerate(self.sections):
            for s2 in self.sections[i + 1:]:
                diff = s1.data[self.token] - s2.data[self.token]
                defects.append(float(np.linalg.norm(diff)))
        return float(np.mean(defects))


# ── Sparse codes (kept for CLT compatibility) ─────────────────────────────────

@dataclass
class SparseCodes:
    """CLT-compatible sparse feature codes for one hook point."""
    hook:       str
    layer:      int
    block:      int
    # parallel arrays: one entry per active feature across all tokens
    token_idx:  np.ndarray   # uint32
    feature_id: np.ndarray   # uint32
    value:      np.ndarray   # float16

    def to_dict(self) -> dict:
        return {
            'hook': self.hook, 'layer': self.layer, 'block': self.block,
            'token_idx':  self.token_idx.tolist(),
            'feature_id': self.feature_id.tolist(),
            'value':      self.value.astype(float).tolist(),
        }


# ── Cochain complex ────────────────────────────────────────────────────────────
# Replaces TraceStore — now has algebraic structure

class CochainComplex:
    """
    C⁰ = sections over vertices (individual hook points)
    C¹ = sections over edges   (overlapping hook pairs)
    C² = sections over faces   (triple overlaps: D1∩D2∩attention)

    δ⁰: C⁰ → C¹  coboundary = restriction disagreement
    δ¹: C¹ → C²  coboundary = holonomy around triangle

    ker(δ⁰) / im(δ⁻¹) = H⁰ = globally consistent sections
    ker(δ¹) / im(δ⁰)  = H¹ = topological obstructions

    Replaces TraceStore — same data, now with δ operators.
    """

    def __init__(self):
        self.c0: Dict[str, Section] = {}         # hook_key → section
        self.c1: Dict[tuple, np.ndarray] = {}    # (hook_i, hook_j) → defect vec
        self.stalks: Dict[tuple, Stalk] = {}     # (layer, token) → stalk
        self.spectral_gap: float = 0.0           # attached by core after L computation

    # ── section key ───────────────────────────────────────────────────────────

    @staticmethod
    def _key(section: 'Section') -> str:
        return f"{section.base.hook}@L{section.base.layer_start}B{section.base.block}"

    def add_section(self, section: Section):
        key = self._key(section)
        self.c0[key] = section
        # Update stalks
        T = section.data.shape[0]
        for t in range(T):
            stalk_key = (section.base.layer_start, t)
            if stalk_key not in self.stalks:
                self.stalks[stalk_key] = Stalk(
                    layer=section.base.layer_start, token=t)
            self.stalks[stalk_key].sections.append(section)

    # ── coboundary operator ───────────────────────────────────────────────────

    def coboundary(self, s1_key: str, s2_key: str) -> float:
        """
        δ(s)_{ij} = ρ_{i←ij}(sᵢ) - ρ_{j←ij}(sⱼ)

        This IS the PSL soft_defect, formally defined.
        When this is zero everywhere: sheaf has global section.
        When nonzero: topological obstruction exists.
        """
        s1 = self.c0.get(s1_key)
        s2 = self.c0.get(s2_key)
        if s1 is None or s2 is None:
            return 0.0
        # Restrict both to their overlap (shared tokens)
        T = min(s1.data.shape[0], s2.data.shape[0])
        diff = s1.data[:T].astype(np.float32) - s2.data[:T].astype(np.float32)
        defect = float(np.linalg.norm(diff))
        self.c1[(s1_key, s2_key)] = diff
        return defect

    # ── cohomology estimates ──────────────────────────────────────────────────

    def h0_dimension(self) -> int:
        """
        dim H⁰ = number of independent globally consistent sections.
        Approximation: count stalk clusters with defect < ε.
        Exact: kernel dimension of coboundary matrix.
        """
        consistent = sum(
            1 for stalk in self.stalks.values()
            if stalk.consistency_defect() < 1e-3
        )
        return consistent

    def h1_generators(self) -> List[tuple]:
        """
        H¹ generators = minimal loops with nonzero holonomy.
        These are the irremovable logical obstructions.
        """
        hooks = list(self.c0.keys())
        generators = []
        for i, h1 in enumerate(hooks):
            for j, h2 in enumerate(hooks[i + 1:], i + 1):
                for h3 in hooks[j + 1:]:
                    d12 = self.coboundary(h1, h2)
                    d23 = self.coboundary(h2, h3)
                    d31 = self.coboundary(h3, h1)
                    holonomy = d12 + d23 + d31
                    if holonomy > 1e-2:
                        generators.append((h1, h2, h3, holonomy))
        return sorted(generators, key=lambda x: -x[3])

    # ── serialisation (backward-compatible TraceStore interface) ──────────────

    def to_jsonl(self, path: str):
        import pathlib
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, 'w') as f:
            for key, section in self.c0.items():
                if section.sparse is not None:
                    f.write(json.dumps({
                        'type':  'section',
                        'key':   str(key),
                        **section.sparse.to_dict()
                    }) + '\n')
            h1 = self.h1_generators()
            f.write(json.dumps({
                'type':          'cohomology',
                'h0':            self.h0_dimension(),
                'h1_count':      len(h1),
                'h1_generators': [list(g) for g in h1],
                'spectral_gap':  self.spectral_gap,
            }) + '\n')

    def __repr__(self):
        return (f'CochainComplex(sections={len(self.c0)}, '
                f'stalks={len(self.stalks)}, '
                f'spectral_gap={self.spectral_gap:.4f})')


# ── Legacy stubs (kept for any remaining import sites) ────────────────────────

@dataclass
class TopoSketch:
    """Legacy sketch type — use CochainComplex.h0_dimension() instead."""
    hook:      str
    layer:     int
    block:     int
    b0_pos:    int = 0
    b0_neg:    int = 0
    b0_cancel: int = 0
    pi_pos:    Optional[np.ndarray] = None
    pi_neg:    Optional[np.ndarray] = None

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items()
             if v is not None and not isinstance(v, np.ndarray)}
        if self.pi_pos is not None:
            d['pi_pos'] = self.pi_pos.tolist()
        if self.pi_neg is not None:
            d['pi_neg'] = self.pi_neg.tolist()
        return d


class SIR:
    """Legacy S-IR accumulator — retained for compatibility."""
    def __init__(self):
        self.nodes: list = []

    def add(self, node):
        self.nodes.append(node)
        return node


# TraceStore alias so old import paths continue to resolve
TraceStore = CochainComplex
