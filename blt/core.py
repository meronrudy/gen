"""
BLT core — sheaf-theoretic rewrite.

Hooks install a sheaf over the model's computation graph, not a logger.
BLT.run() now returns a CochainComplex instead of a TraceStore.
Every captured activation becomes a Section over an OpenSet.
"""
from __future__ import annotations

import hashlib
import time
import numpy as np
from typing import List, Optional

from .hooks import HookSpec
from .ir import CochainComplex, Section, OpenSet, SparseCodes
from .encoder import BLTEncoder
from .tda import sheaf_laplacian, spectral_gap, online_sketch
from .intervention import Intervention


class BLT:
    """
    Block-Level Transcoder instrumentation harness.

    Usage:
        blt   = BLT.attach(model, tokenizer)
        complex = blt.run(["prompt text"])
        complex.to_jsonl("out/trace.jsonl")
    """

    def __init__(self, model, tokenizer, hook_spec: HookSpec,
                 n_features: int = 512, top_k: int = 32):
        self.model      = model
        self.tokenizer  = tokenizer
        self.hook_spec  = hook_spec
        cfg             = model.config
        self.d_model    = cfg.hidden_size
        self.n_layers   = cfg.num_hidden_layers
        self.encoder    = BLTEncoder(self.d_model, n_features, top_k)

    @classmethod
    def attach(cls, model, tokenizer,
               hook_spec: Optional[HookSpec] = None,
               **kw) -> 'BLT':
        if hook_spec is None:
            hook_spec = HookSpec.from_model_config(model.config)
        return cls(model, tokenizer, hook_spec, **kw)

    # ── Forward pass with hooks ────────────────────────────────────────────────

    def run(self, prompts: List[str],
            interventions: Optional[List[Intervention]] = None,
            max_new_tokens: int = 0) -> CochainComplex:
        """
        Run the model on prompts, capturing the activation sheaf.
        Returns a CochainComplex over the model's hook topology.
        """
        import torch

        complex = CochainComplex()

        _captured: dict = {}

        def _make_hook(tag: str, layer: int, block: int,
                       intervention: Optional[Intervention] = None):
            def hook_fn(module, inp, out):
                act = out[0] if isinstance(out, tuple) else out
                arr = act.detach().float().cpu().numpy()  # (B, T, d)
                arr = arr[0]                              # (T, d)
                if intervention and intervention.target == tag and (
                        intervention.layer == -1 or intervention.layer == layer):
                    arr = intervention.apply(arr)
                _captured[(tag, layer, block)] = arr
            return hook_fn

        handles = []
        try:
            handles = self._install_hooks(_make_hook, interventions or [])
            for prompt in prompts:
                _captured.clear()
                inputs = self.tokenizer(
                    prompt, return_tensors='pt',
                    truncation=True, max_length=512)
                device = next(self.model.parameters()).device
                inputs = {k: v.to(device) for k, v in inputs.items()}
                with __import__('torch').no_grad():
                    _ = self.model(**inputs)
                n_tokens = inputs['input_ids'].shape[1]
                self._process_captures_sheaf(_captured, complex, n_tokens)
        finally:
            for h in handles:
                h.remove()

        return complex

    # ── Sheaf construction from captures ──────────────────────────────────────

    def _process_captures_sheaf(
        self, captured: dict,
        complex: CochainComplex,
        n_tokens: int,
    ):
        """
        Replaces _process_captures.
        Each captured activation becomes a Section over an OpenSet.
        Sections are added to the CochainComplex.
        Coboundary is computed automatically on insertion.
        After all sections are added the sheaf Laplacian is computed
        and its spectral gap is attached to the complex.
        """
        for (tag, layer, block), arr in captured.items():
            open_set = OpenSet(
                layer_start=layer,
                layer_end=layer,
                hook=tag,
                block=block,
            )
            codes = self.encoder.encode(arr, tag, layer, block)
            section = Section(
                base=open_set,
                data=arr.astype(np.float16),
                is_bridge=(tag == 'post-attention'),
                sparse=codes,
            )
            complex.add_section(section)

        # Compute sheaf Laplacian and attach spectral gap
        L   = sheaf_laplacian(complex)
        gap = spectral_gap(L)
        complex.spectral_gap = gap

    # ── Hook installation ──────────────────────────────────────────────────────

    def _install_hooks(self, make_hook_fn, interventions):
        """Install PyTorch forward hooks on the model's sublayers."""
        handles = []
        layer_type_map = self.hook_spec.layer_type_map

        def find_iv(tag, layer):
            for iv in interventions:
                if iv.target == tag and (iv.layer == -1 or iv.layer == layer):
                    return iv
            return None

        layers       = self._get_layers()
        block_idx    = 0
        linear_count = 0

        for i, layer_module in enumerate(layers):
            ltype = layer_type_map.get(i, 'linear')
            if ltype == 'linear':
                local_d = (linear_count % 3) + 1  # 1, 2, 3
                tag     = f'post-D{local_d}'
                iv      = find_iv(tag, i)
                hook    = make_hook_fn(tag, i, block_idx, iv)
                sub     = self._get_mlp(layer_module)
                if sub is not None:
                    handles.append(sub.register_forward_hook(hook))
                linear_count += 1
            else:  # full attention layer
                tag  = 'post-attention'
                iv   = find_iv(tag, i)
                hook = make_hook_fn(tag, i, block_idx, iv)
                sub  = self._get_attn(layer_module)
                if sub is not None:
                    handles.append(sub.register_forward_hook(hook))

                tag2  = 'block-output'
                iv2   = find_iv(tag2, i)
                hook2 = make_hook_fn(tag2, i, block_idx, iv2)
                handles.append(layer_module.register_forward_hook(hook2))

                block_idx    += 1
                linear_count  = 0

        return handles

    def _get_layers(self):
        m = self.model
        if hasattr(m, 'model') and hasattr(m.model, 'layers'):
            return m.model.layers
        if hasattr(m, 'transformer') and hasattr(m.transformer, 'h'):
            return m.transformer.h
        raise RuntimeError('Cannot find transformer layers. '
                           'Add a custom _get_layers override.')

    def _get_mlp(self, layer_module):
        for attr in ('mlp', 'feed_forward', 'ffn'):
            if hasattr(layer_module, attr):
                return getattr(layer_module, attr)
        return None

    def _get_attn(self, layer_module):
        for attr in ('self_attn', 'attn', 'attention'):
            if hasattr(layer_module, attr):
                return getattr(layer_module, attr)
        return None

    # ── Attribution graph export (Circuit-Tracer compatible) ──────────────────

    def to_attribution_graph(self, complex: CochainComplex) -> dict:
        """
        Export a BLT trace as a simplified attribution graph dict.
        Compatible with BluelightAI circuit-tracer JSON schema.
        Accepts a CochainComplex (was TraceStore).
        """
        nodes, edges = [], []
        prev_hook_features: dict = {}

        for key, section in complex.c0.items():
            codes = section.sparse
            if codes is None:
                continue
            cur_features = {}
            for ti, fi, v in zip(codes.token_idx.tolist(),
                                  codes.feature_id.tolist(),
                                  codes.value.tolist()):
                node_id = f'L{codes.layer}_{codes.hook}_F{fi}_T{ti}'
                nodes.append({
                    'id':        node_id,
                    'layer':     codes.layer,
                    'hook':      codes.hook,
                    'feature_id': fi,
                    'token_pos': ti,
                    'activation': float(v),
                    'attn_type': self.hook_spec.layer_type_map.get(
                        codes.layer, 'linear'),
                })
                cur_features[fi] = node_id
            for fi, src_id in prev_hook_features.items():
                if fi in cur_features:
                    edges.append({
                        'src': src_id, 'dst': cur_features[fi], 'weight': 1.0})
            prev_hook_features = cur_features

        return {'nodes': nodes, 'edges': edges}
