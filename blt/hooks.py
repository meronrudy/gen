"""HookSpec: describes which activation points to capture per 3:1 block."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List

HOOK_NAMES = ['pre-D1', 'post-D1', 'post-D2', 'post-D3',
              'post-attention', 'block-output']

@dataclass
class HookSpec:
    """
    Minimal hook specification for a 3:1 hybrid block.
    layer_type_map: {layer_index -> 'linear' | 'full'}
    capture_acts: store raw (float16) activations for these hooks (expensive!)
    """
    layer_type_map: dict  # {int: 'linear'|'full'}
    capture_hooks: List[str] = field(
        default_factory=lambda: list(HOOK_NAMES))
    capture_acts: List[str] = field(default_factory=list)  # opt-in only

    # Derived: which layers start a new 3:1 block
    @property
    def block_starts(self) -> List[int]:
        linear_layers = sorted(
            l for l, t in self.layer_type_map.items() if t == 'linear')
        starts = []
        for i, l in enumerate(linear_layers):
            if i % 3 == 0:
                starts.append(l)
        return starts

    @staticmethod
    def from_model_config(cfg) -> 'HookSpec':
        """Build from a HuggingFace model config with layer_types attribute."""
        if hasattr(cfg, 'layer_types'):
            layer_types = {i: t for i, t in enumerate(cfg.layer_types)}
        else:
            # Default: 3:1 pattern
            n = getattr(cfg, 'num_hidden_layers', 24)
            layer_types = {i: ('full' if (i + 1) % 4 == 0 else 'linear')
                           for i in range(n)}
        return HookSpec(layer_type_map=layer_types)
