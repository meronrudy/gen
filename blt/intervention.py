"""Intervention primitives: feature clamping, tract-state perturbation."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class Intervention:
    """
    target     : hook name, e.g. 'post-D2'
    layer      : model layer index (-1 = all)
    feature_id : feature to perturb (-1 = all active features)
    strength   : alpha — additive or multiplicative strength
    mode       : 'clamp' | 'scale' | 'zero'
    """
    target: str
    layer: int = -1
    feature_id: int = -1
    strength: float = 1.0
    mode: str = 'scale'  # 'clamp' | 'scale' | 'zero'

    def apply(self, acts):
        """Apply intervention to a numpy array (T, d_model)."""
        import numpy as np
        acts = acts.copy().astype(np.float32)
        if self.mode == 'zero':
            acts[:] = 0.0
        elif self.mode == 'scale':
            acts *= self.strength
        elif self.mode == 'clamp':
            acts = np.clip(acts, -self.strength, self.strength)
        return acts
