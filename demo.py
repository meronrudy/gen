"""
BLT + TDA demo — sheaf-theoretic edition.
Run: python demo.py [--model Qwen/Qwen3.5-2B] [--tiny]
"""
import argparse
import json
import sys
import numpy as np


def run_demo(model_name: str = 'Qwen/Qwen3.5-2B', tiny: bool = False):
    from blt import BLT
    from blt.ir import CochainComplex
    from blt.intervention import Intervention
    from blt.metrics import cohomological_health, bridge_dependence_curve

    print(f'\n=== BLT + TDA Sheaf Demo (model={model_name}) ===\n')

    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch

    print('Loading tokenizer and model...')
    tok   = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map='auto',
        trust_remote_code=True,
    )
    model.eval()
    print(f'  Parameters: {sum(p.numel() for p in model.parameters()):,}')

    blt = BLT.attach(model, tok, n_features=512, top_k=32)
    print(f'  Layer type map: {dict(list(blt.hook_spec.layer_type_map.items())[:8])} ...')
    print(f'  Block starts  : {blt.hook_spec.block_starts}\n')

    prompts = [
        'The capital of France is',
        'If Alice is taller than Bob, and Bob is taller than Carol, then',
    ]

    # ── Baseline sheaf ────────────────────────────────────────────────────────
    print('Running baseline trace...')
    complex_base = blt.run(prompts)
    print(f'  {complex_base}')
    complex_base.to_jsonl('out/trace_baseline.jsonl')
    print('  Saved -> out/trace_baseline.jsonl')

    # ── Cohomological health ──────────────────────────────────────────────────
    health = cohomological_health(complex_base)
    print('\nCohomological health:')
    for k, v in health.items():
        if k != 'h1_generators':
            print(f'  {k:22s}: {v}')
    if health['h1_generators']:
        print(f'  h1_generators        : top {len(health["h1_generators"])} loops')
        for g in health['h1_generators'][:3]:
            print(f'    {g[0]} → {g[1]} → {g[2]}  holonomy={g[3]:.4f}')

    # ── Attribution graph export ───────────────────────────────────────────────
    graph = blt.to_attribution_graph(complex_base)
    with open('out/attribution_graph.json', 'w') as f:
        json.dump(graph, f, indent=2)
    print(f'\nAttribution graph: {len(graph["nodes"])} nodes, '
          f'{len(graph["edges"])} edges -> out/attribution_graph.json')

    # ── Intervention sweep ────────────────────────────────────────────────────
    print('\nRunning intervention sweep (scale post-attention by α)...')
    complexes_by_alpha = {0.0: complex_base}
    for alpha in [0.5, 1.5]:
        iv = Intervention(target='post-attention', layer=-1,
                          mode='scale', strength=alpha)
        c_iv = blt.run(prompts, interventions=[iv])
        complexes_by_alpha[alpha] = c_iv
        h = cohomological_health(c_iv)
        print(f'  α={alpha:.1f}: spectral_gap={h["spectral_gap"]:.4f}  '
              f'susceptibility={h["susceptibility"]:.4f}  '
              f'h0={h["h0"]}')

    # ── Bridge-dependence curve ───────────────────────────────────────────────
    bd = bridge_dependence_curve(complexes_by_alpha)
    print('\nBridge-dependence:')
    for a, b in zip(bd['alphas'], bd['bd']):
        bar = '█' * int(b * 40)
        print(f'  α={a:.1f} BD={b:.3f} {bar}')

    # ── Offline PH on random cloud ────────────────────────────────────────────
    print('\nOffline persistent homology (random feature embeddings)...')
    from blt.tda import offline_persistence, persistence_image
    rng   = np.random.default_rng(0)
    cloud = rng.standard_normal((64, 16)).astype(np.float32)
    dgms  = offline_persistence(cloud, maxdim=1)
    if 'error' not in dgms:
        dgm0 = np.array(dgms['dgms'][0])
        pi   = persistence_image(dgm0)
        print(f'  H0 persistence diagram : {len(dgm0)} points')
        print(f'  Persistence image norm : {np.linalg.norm(pi):.4f}')
    else:
        print(f'  Skipped: {dgms["error"]}')

    print('\n=== Demo complete. Output files in out/ ===\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen3.5-2B')
    ap.add_argument('--tiny', action='store_true',
                    help='Use GPT-2 instead (no GPU required)')
    args = ap.parse_args()
    run_demo(model_name='gpt2' if args.tiny else args.model, tiny=args.tiny)
