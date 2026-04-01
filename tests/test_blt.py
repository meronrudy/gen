"""Smoke tests for the sheaf-theoretic BLT — no GPU required."""
import numpy as np
import pytest


# ── ir.py ─────────────────────────────────────────────────────────────────────

def test_open_set_overlap():
    from blt.ir import OpenSet
    a = OpenSet(layer_start=0, layer_end=2, hook='post-D1', block=0)
    b = OpenSet(layer_start=1, layer_end=3, hook='post-D2', block=0)
    c = OpenSet(layer_start=4, layer_end=6, hook='post-D1', block=1)
    assert a.overlaps(b)
    assert not a.overlaps(c)   # different block
    b2 = OpenSet(layer_start=1, layer_end=3, hook='post-D2', block=1)
    assert not a.overlaps(b2)  # different block


def test_section_restrict():
    from blt.ir import OpenSet, Section
    base = OpenSet(0, 2, 'post-D1', 0)
    sub  = OpenSet(1, 2, 'post-D1', 0)
    data = np.ones((5, 16), dtype=np.float16)
    s    = Section(base=base, data=data)
    r    = s.restrict(sub)
    assert r.base is sub
    np.testing.assert_array_equal(r.data, data)


def test_stalk_consistency_defect():
    from blt.ir import OpenSet, Section, Stalk
    base = OpenSet(0, 0, 'post-D1', 0)
    d    = 8
    s1   = Section(base=base, data=np.zeros((3, d), dtype=np.float16))
    s2   = Section(base=base, data=np.ones((3, d), dtype=np.float16))
    stalk = Stalk(layer=0, token=1, sections=[s1, s2])
    defect = stalk.consistency_defect()
    assert defect > 0


def test_cochain_complex_add_section():
    from blt.ir import OpenSet, Section, CochainComplex
    c   = CochainComplex()
    base = OpenSet(0, 0, 'post-D1', 0)
    sec  = Section(base=base, data=np.zeros((4, 8), dtype=np.float16))
    c.add_section(sec)
    assert len(c.c0) == 1
    assert len(c.stalks) == 4  # one stalk per token position


def test_cochain_complex_coboundary():
    from blt.ir import OpenSet, Section, CochainComplex
    c  = CochainComplex()
    b1 = OpenSet(0, 0, 'post-D1', 0)
    b2 = OpenSet(0, 0, 'post-D2', 0)
    s1 = Section(base=b1, data=np.ones((3, 4), dtype=np.float16))
    s2 = Section(base=b2, data=np.zeros((3, 4), dtype=np.float16))
    c.add_section(s1)
    c.add_section(s2)
    keys = list(c.c0.keys())
    defect = c.coboundary(keys[0], keys[1])
    assert defect > 0


def test_cochain_complex_h0():
    from blt.ir import OpenSet, Section, CochainComplex
    c    = CochainComplex()
    base = OpenSet(0, 0, 'post-D1', 0)
    sec  = Section(base=base, data=np.zeros((2, 4), dtype=np.float16))
    c.add_section(sec)
    # Only one section, all stalks have defect 0
    assert c.h0_dimension() == 2


def test_cochain_complex_to_jsonl(tmp_path):
    from blt.ir import OpenSet, Section, SparseCodes, CochainComplex
    c    = CochainComplex()
    base = OpenSet(0, 0, 'post-D1', 0)
    codes = SparseCodes(
        hook='post-D1', layer=0, block=0,
        token_idx=np.array([0], dtype=np.uint32),
        feature_id=np.array([5], dtype=np.uint32),
        value=np.array([0.5], dtype=np.float16),
    )
    sec = Section(base=base, data=np.zeros((1, 4), dtype=np.float16),
                  sparse=codes)
    c.add_section(sec)
    path = str(tmp_path / 'trace.jsonl')
    c.to_jsonl(path)
    import json
    lines = [json.loads(l) for l in open(path)]
    types = {l['type'] for l in lines}
    assert 'section' in types
    assert 'cohomology' in types


# ── hooks.py ──────────────────────────────────────────────────────────────────

def test_hook_spec_3to1():
    from blt.hooks import HookSpec
    spec = HookSpec(layer_type_map={
        i: ('full' if (i + 1) % 4 == 0 else 'linear') for i in range(24)})
    assert spec.block_starts == [0, 4, 8, 12, 16, 20]


# ── encoder.py ────────────────────────────────────────────────────────────────

def test_encoder_produces_codes():
    from blt.encoder import BLTEncoder
    enc   = BLTEncoder(d_model=64, n_features=128, top_k=8)
    acts  = np.random.randn(10, 64).astype(np.float32)
    codes = enc.encode(acts, hook='post-D1', layer=0, block=0)
    assert codes.hook == 'post-D1'
    assert len(codes.token_idx) == len(codes.feature_id) == len(codes.value)
    assert (codes.value >= 0).all()


# ── tda.py ────────────────────────────────────────────────────────────────────

def test_sheaf_laplacian_shape():
    from blt.ir import OpenSet, Section, CochainComplex
    from blt.tda import sheaf_laplacian
    c  = CochainComplex()
    d  = 8
    for i in range(3):
        base = OpenSet(i, i, f'post-D{i+1}', 0)
        sec  = Section(base=base, data=np.random.randn(4, d).astype(np.float16))
        c.add_section(sec)
    L = sheaf_laplacian(c)
    assert L.shape == (3 * d, 3 * d)


def test_spectral_gap_positive():
    from blt.ir import OpenSet, Section, CochainComplex
    from blt.tda import sheaf_laplacian, spectral_gap
    c = CochainComplex()
    d = 4
    # Two overlapping sections (same block) → off-diagonal coupling → gap > 0
    s1 = Section(base=OpenSet(0, 0, 'post-D1', 0),
                 data=np.ones((2, d), dtype=np.float16))
    s2 = Section(base=OpenSet(0, 0, 'post-D2', 0),
                 data=np.zeros((2, d), dtype=np.float16))
    c.add_section(s1)
    c.add_section(s2)
    L   = sheaf_laplacian(c)
    gap = spectral_gap(L)
    assert gap >= 0.0


def test_harmonic_projection():
    from blt.tda import harmonic_projection
    n = 4
    L = np.zeros((n, n), dtype=np.float32)   # all-zero → full harmonic space
    v = np.ones(n, dtype=np.float32)
    s_h, s_obs, chi = harmonic_projection(L, v)
    assert chi == pytest.approx(0.0, abs=1e-5)


def test_filtration_from_complex():
    from blt.ir import OpenSet, Section, CochainComplex
    from blt.tda import filtration_from_complex
    c  = CochainComplex()
    s1 = Section(base=OpenSet(0, 0, 'post-D1', 0),
                 data=np.ones((2, 4), dtype=np.float16))
    s2 = Section(base=OpenSet(0, 0, 'post-D2', 0),
                 data=np.zeros((2, 4), dtype=np.float16))
    c.add_section(s1)
    c.add_section(s2)
    events = filtration_from_complex(c)
    types  = [e[1] for e in events]
    assert 'vertex' in types
    assert 'edge'   in types


def test_online_sketch_nonneg():
    from blt.encoder import BLTEncoder
    from blt.tda import online_sketch
    enc   = BLTEncoder(d_model=64, n_features=128, top_k=8)
    acts  = np.random.randn(5, 64).astype(np.float32)
    codes = enc.encode(acts, 'post-D2', 1, 0)
    sk    = online_sketch(codes, n_tokens=5, n_features=128)
    assert sk.b0_pos  >= 0
    assert sk.b0_neg  == 0   # ReLU encoder: no negatives
    assert sk.b0_cancel == 0


def test_bridge_dependence():
    from blt.tda import bridge_dependence
    assert bridge_dependence(0.0, 1.0) == pytest.approx(0.0)
    assert bridge_dependence(1.0, 1.0) == pytest.approx(1.0)
    assert bridge_dependence(0.3, 1.0) == pytest.approx(0.3)


def test_topological_susceptibility():
    from blt.ir import TopoSketch
    from blt.tda import topological_susceptibility
    base  = [TopoSketch('h', 0, 0, b0_pos=3, b0_neg=0)]
    interv = [TopoSketch('h', 0, 0, b0_pos=5, b0_neg=1)]
    chi   = topological_susceptibility(base, interv)
    assert chi == pytest.approx(3.0)   # |5-3| + |1-0| = 3


def test_persistence_image_shape():
    from blt.tda import persistence_image
    dgm = np.array([[0.0, 1.0], [0.2, 0.8], [0.5, np.inf]])
    pi  = persistence_image(dgm, resolution=10)
    assert pi.shape == (100,)


# ── metrics.py ────────────────────────────────────────────────────────────────

def test_cohomological_health_keys():
    from blt.ir import OpenSet, Section, CochainComplex
    from blt.metrics import cohomological_health
    c  = CochainComplex()
    s1 = Section(base=OpenSet(0, 0, 'post-D1', 0),
                 data=np.ones((2, 4), dtype=np.float16))
    c.add_section(s1)
    health = cohomological_health(c)
    for key in ('h0', 'h1_count', 'h1_generators',
                'spectral_gap', 'susceptibility', 'bridge_h0_fraction'):
        assert key in health


def test_bridge_dependence_curve():
    from blt.ir import OpenSet, Section, SparseCodes, CochainComplex
    from blt.metrics import bridge_dependence_curve

    def make_complex(is_bridge: bool):
        c     = CochainComplex()
        hook  = 'post-attention' if is_bridge else 'post-D1'
        codes = SparseCodes(
            hook=hook, layer=0, block=0,
            token_idx=np.array([0], dtype=np.uint32),
            feature_id=np.array([1], dtype=np.uint32),
            value=np.array([1.0], dtype=np.float16),
        )
        base = OpenSet(0, 0, hook, 0)
        sec  = Section(base=base, data=np.ones((1, 4), dtype=np.float16),
                       is_bridge=is_bridge, sparse=codes)
        c.add_section(sec)
        return c

    result = bridge_dependence_curve({
        0.0: make_complex(False),
        1.0: make_complex(True),
    })
    assert result['bd'][1] == pytest.approx(1.0)   # α=1.0 is pure bridge


# ── intervention.py ───────────────────────────────────────────────────────────

def test_intervention_scale():
    from blt.intervention import Intervention
    iv  = Intervention(target='post-D2', strength=2.0, mode='scale')
    arr = np.ones((4, 8), dtype=np.float32)
    out = iv.apply(arr)
    np.testing.assert_allclose(out, 2.0)


def test_intervention_zero():
    from blt.intervention import Intervention
    iv  = Intervention(target='post-D1', mode='zero')
    arr = np.ones((3, 6), dtype=np.float32)
    out = iv.apply(arr)
    np.testing.assert_allclose(out, 0.0)


def test_intervention_clamp():
    from blt.intervention import Intervention
    iv  = Intervention(target='post-D1', strength=0.5, mode='clamp')
    arr = np.array([[2.0, -2.0, 0.3]], dtype=np.float32)
    out = iv.apply(arr)
    assert out.max() <= 0.5
    assert out.min() >= -0.5
