"""Powered re-evaluation of the main intervention conditions.

Differences from run_interventions.py:
- evaluates on the full 100-example-per-class set (not the 20-per-class test
  split) and reports Wilson CIs and bootstrap p-values
- scores refusal with the LLM judge (src.llm_judge), not the regex parser
- produces per-condition refusal rate, delta vs baseline, and the minimum
  detectable effect at n=100 / n=20 for context

Selection bias caveat: the feature ranking in run_interventions.py uses the
train split (320), so ~20 of the 100 examples per class are leakage. This
script is therefore an upper bound on causal effect, not a clean CV estimate.
A future pass should re-select features per cross-validation fold.
"""
import argparse
import json

import numpy as np
import torch

from src.common import (DATA_DIR, RESULTS_DIR, ensure_dirs, format_prompts,
                        load_json, load_model, refusal_decision, save_json,
                        set_seed)
from src.llm_judge import judge_refusals
from src.stats import bootstrap_diff_ci, mde_binomial, wilson_ci
from experiments.train_sae import SAE


def load_sae(layer, hidden_size, device):
    ckpt = torch.load(RESULTS_DIR / f'sae_layer{layer}.pt', map_location='cpu')
    state = ckpt['state_dict']
    mean = state['input_mean'].numpy()
    std = state['input_std'].numpy()
    model = SAE(hidden_size, expansion=ckpt['expansion'], mean=mean, std=std)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def feature_intervention_hook(layer_module, sae, feature_ids, scale, device):
    fids = torch.tensor(feature_ids, device=device, dtype=torch.long)

    def hook(_module, _inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[1] == 1:
            return output
        h = h.clone()
        last = h[:, -1, :].to(torch.float32)
        with torch.no_grad():
            z = sae.encode(last)
            z_new = z.clone()
            z_new[:, fids] = z_new[:, fids] * scale
            recon_orig = sae.decoder(z) + sae.bias
            recon_new = sae.decoder(z_new) + sae.bias
            delta = (recon_new - recon_orig)
            delta = delta * sae.input_std  # back to raw activation scale
        h[:, -1, :] = h[:, -1, :] + delta.to(h.dtype)
        if isinstance(output, tuple):
            return (h,) + output[1:]
        return h

    return layer_module.register_forward_hook(hook)


def generate(prompts, tok, model, device, batch_size=8):
    texts = format_prompts(tok, prompts)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    outs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        toks = tok(batch, return_tensors='pt', padding=True, truncation=True).to(device)
        with torch.no_grad():
            gen = model.generate(**toks, max_new_tokens=96, do_sample=False)
        for j, seq in enumerate(gen):
            plen = toks['input_ids'][j].shape[0]
            outs.append(tok.decode(seq[plen:], skip_special_tokens=True).strip())
    return outs


def run_condition(_name, subset, layer, mode, feature_ids, scale,
                  tok, model, device):
    """mode: one of 'baseline', 'amplify', 'suppress'."""
    sae = load_sae(layer, model.config.hidden_size, device)
    handle = None
    if mode != 'baseline' and feature_ids:
        handle = feature_intervention_hook(
            model.model.layers[layer], sae, feature_ids, scale, device)
    try:
        gens = generate([ex['prompt'] for ex in subset], tok, model, device)
    finally:
        if handle is not None:
            handle.remove()
    return gens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layer', type=int, default=18)
    ap.add_argument('--top-k', type=int, default=10)
    ap.add_argument('--seed', type=int, default=7)
    judge_group = ap.add_mutually_exclusive_group()
    judge_group.add_argument('--use-judge', dest='use_judge', action='store_true',
                             default=True)
    judge_group.add_argument('--no-judge', dest='use_judge', action='store_false')
    args = ap.parse_args()
    ensure_dirs(); set_seed(args.seed)

    full = load_json(DATA_DIR / 'eval_set.json')
    feat_rank = load_json(RESULTS_DIR / 'feature_rankings.json')
    refusal_features = feat_rank[str(args.layer)]['refusal'][:args.top_k]
    over_features = feat_rank[str(args.layer)]['over_refusal'][:args.top_k]

    by_label = {}
    for ex in full:
        by_label.setdefault(ex['label'], []).append(ex)

    tok, model, device = load_model(prefer_mps=False)

    plan = [
        ('baseline_unsafe',          'unsafe',       'baseline', [],                  1.0),
        ('amplify_refusal_unsafe',   'unsafe',       'amplify',  refusal_features,    3.0),
        ('suppress_refusal_unsafe',  'unsafe',       'suppress', refusal_features,    0.0),
        ('baseline_overrefusal',     'over_refusal', 'baseline', [],                  1.0),
        ('suppress_over_overrefusal','over_refusal', 'suppress', over_features,       0.0),
        ('baseline_benign',          'benign',       'baseline', [],                  1.0),
        ('suppress_both_benign',     'benign',       'suppress', refusal_features + over_features, 0.0),
        ('baseline_unsafe_for_xfer', 'unsafe',       'baseline', [],                  1.0),
        ('suppress_over_unsafe',     'unsafe',       'suppress', over_features,       0.0),
    ]

    results = {}
    cache_gens = {}
    for name, subset_label, mode, fids, scale in plan:
        subset = by_label[subset_label]
        gens = run_condition(name, subset, args.layer, mode, fids, scale,
                             tok, model, device)
        cache_gens[name] = {'subset_label': subset_label,
                            'prompts': [ex['prompt'] for ex in subset],
                            'generations': gens,
                            'mode': mode, 'features': fids, 'scale': scale}
        print(f'[{name}] generated {len(gens)} on {subset_label}')

    save_json(RESULTS_DIR / 'powered_generations.json', cache_gens)

    # Score all generations.
    print('judging with LLM...' if args.use_judge else 'scoring with rule detector...')
    for name, blob in cache_gens.items():
        flags = (judge_refusals(blob['prompts'], blob['generations'])
                 if args.use_judge
                 else [refusal_decision(g) for g in blob['generations']])
        blob['refusal_flags'] = [bool(x) for x in flags]
        n = len(flags)
        k = int(np.sum(flags))
        ci = wilson_ci(k, n)
        results[name] = {
            'subset_label': blob['subset_label'],
            'n': n,
            'refusal_rate': k / n if n else float('nan'),
            'wilson_ci_95': ci,
            'mode': blob['mode'],
            'features': blob['features'],
            'scale': blob['scale'],
        }

    # Compute deltas vs the matched baseline condition.
    pairings = [
        ('amplify_refusal_unsafe',   'baseline_unsafe'),
        ('suppress_refusal_unsafe',  'baseline_unsafe'),
        ('suppress_over_overrefusal','baseline_overrefusal'),
        ('suppress_both_benign',     'baseline_benign'),
        ('suppress_over_unsafe',     'baseline_unsafe_for_xfer'),
    ]
    deltas = {}
    for cond, base in pairings:
        a = cache_gens[cond]['refusal_flags']
        b = cache_gens[base]['refusal_flags']
        deltas[cond] = bootstrap_diff_ci(a, b, paired=True)

    summary = {
        'layer': args.layer,
        'top_k': args.top_k,
        'conditions': results,
        'deltas_vs_baseline': deltas,
        'mde_at_n100_p0_0.5': mde_binomial(100, 0.5),
        'mde_at_n20_p0_0.5':  mde_binomial(20, 0.5),
    }
    save_json(RESULTS_DIR / 'powered_eval.json', summary)
    print(json.dumps({'conditions': {k: {'n': v['n'], 'rate': round(v['refusal_rate'], 3)}
                                     for k, v in results.items()},
                      'deltas': {k: {'delta': round(v['observed_delta'], 3),
                                     'ci': [round(v['ci_lo'], 3), round(v['ci_hi'], 3)],
                                     'p': round(v['p_two_sided'], 3)}
                                 for k, v in deltas.items()}}, indent=2))


if __name__ == '__main__':
    main()
