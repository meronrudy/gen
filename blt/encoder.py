"""
BLT encoder: maps hook activations -> SparseCodes (CLT-compatible).
Minimal version: PCA projection + top-k thresholding (no learned weights).
Replace with a trained transcoder encoder for publication-grade results.
"""
from __future__ import annotations
import numpy as np
from .ir import SparseCodes


class BLTEncoder:
    """
    Stateless sparse encoder. Uses a fixed random projection to simulate
    CLT-style feature extraction without requiring a trained model.
    Swap `encode()` body for a real learned encoder.
    """
    def __init__(self, d_model: int, n_features: int = 512, top_k: int = 32,
                 seed: int = 42):
        rng = np.random.default_rng(seed)
        # Random projection matrix (d_model -> n_features), normalised columns
        W = rng.standard_normal((d_model, n_features)).astype(np.float32)
        W /= np.linalg.norm(W, axis=0, keepdims=True) + 1e-8
        self.W = W
        self.top_k = top_k
        self.n_features = n_features

    def encode(self, acts: np.ndarray, hook: str, layer: int,
               block: int) -> SparseCodes:
        """
        acts : (T, d_model) float32
        Returns SparseCodes with top_k active features per token.
        """
        T = acts.shape[0]
        scores = acts @ self.W          # (T, n_features)
        scores = np.maximum(scores, 0)  # ReLU (JumpReLU-like)

        # Select top-k per token
        k = min(self.top_k, self.n_features)
        top_idx = np.argpartition(scores, -k, axis=1)[:, -k:]  # (T, k)

        token_idx_list, feat_id_list, val_list = [], [], []
        for t in range(T):
            fi = top_idx[t]
            vs = scores[t, fi]
            mask = vs > 0
            token_idx_list.append(np.full(mask.sum(), t, dtype=np.uint32))
            feat_id_list.append(fi[mask].astype(np.uint32))
            val_list.append(vs[mask].astype(np.float16))

        return SparseCodes(
            hook=hook, layer=layer, block=block,
            token_idx=np.concatenate(token_idx_list) if token_idx_list else
                      np.array([], dtype=np.uint32),
            feature_id=np.concatenate(feat_id_list) if feat_id_list else
                       np.array([], dtype=np.uint32),
            value=np.concatenate(val_list) if val_list else
                  np.array([], dtype=np.float16),
        )
