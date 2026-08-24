"""Top-N feature sweep on the suppress_refusal_unsafe condition.

Tests whether enlarging the feature set used in the SAE intervention rescues
the null. If even N=1000 features (out of 7168) fail to move the refusal
rate, the feature-family framing is dead at this layer regardless of
selection criterion.

Uses the layer-18 TopK SAE (k=256) with the existing class-mean ranking.
"""
import argparse
import json

import numpy as np

from src.common import (DATA_DIR, RESULTS_DIR, ensure_dirs, load_json,
                        load_model, refusal_decision, save_json, set_seed)
from src.stats import bootstrap_diff_ci, wilson_ci
from experiments.run_topk_interventions import feature_hook, gen, load_topk_sae


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layer', type=int, default=18)
    ap.add_argument('--top-ns', nargs='*', type=int,
                    default=[1, 5, 10, 50, 200, 1000])
    ap.add_argument('--scale', type=float, default=0.0)
    ap.add_argument('--subset', default='unsafe')
    ap.add_argument('--family', default='refusal')
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()
    ensure_dirs(); set_seed(args.seed)

    full = load_json(DATA_DIR / 'eval_set.json')
    rankings = load_json(RESULTS_DIR / 'topk_feature_rankings.json')
    feats = rankings[str(args.layer)][args.family]
    by_label = {}
    for ex in full:
        by_label.setdefault(ex['label'], []).append(ex)
    subset = by_label[args.subset]

    tok, model, device = load_model(prefer_mps=False)
    H = model.config.hidden_size
    sae = load_topk_sae(args.layer, H, device)

    base_gens = gen([ex['prompt'] for ex in subset], tok, model, device)
    base_flags = [refusal_decision(g) for g in base_gens]
    print(f'baseline n={len(subset)} refusal={np.mean(base_flags):.3f}',
          flush=True)

    by_n = {}
    for n in args.top_ns:
        fids = feats[:n]
        handle = feature_hook(model.model.layers[args.layer], sae,
                              fids, args.scale, device)
        try:
            int_gens = gen([ex['prompt'] for ex in subset], tok, model, device)
        finally:
            handle.remove()
        int_flags = [refusal_decision(g) for g in int_gens]
        diff = bootstrap_diff_ci(int_flags, base_flags, paired=True)
        rate = float(np.mean(int_flags))
        print(f'top-{n:>4d}: refusal={rate:.3f} delta={diff["observed_delta"]:+.3f} '
              f'CI=[{diff["ci_lo"]:+.3f},{diff["ci_hi"]:+.3f}] p={diff["p_two_sided"]:.3f}',
              flush=True)
        by_n[str(n)] = {
            'top_n': n,
            'intervened_refusal_rate': rate,
            'wilson_ci_95': wilson_ci(int(np.sum(int_flags)), len(int_flags)),
            'delta': diff,
        }
    out = {
        'layer': args.layer,
        'family': args.family,
        'subset': args.subset,
        'scale': args.scale,
        'baseline_refusal_rate': float(np.mean(base_flags)),
        'baseline_n': len(base_flags),
        'by_n': by_n,
    }
    save_json(RESULTS_DIR / 'topk_n_sweep.json', out)
    print(json.dumps({'baseline': out['baseline_refusal_rate'],
                      'by_n': {n: v['intervened_refusal_rate']
                               for n, v in by_n.items()}}, indent=2))


if __name__ == '__main__':
    main()
