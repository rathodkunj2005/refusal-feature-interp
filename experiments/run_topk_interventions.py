"""TopK SAE feature interventions, evaluated on the full 100-per-class set
with Wilson CIs, bootstrap p-values, and minimum detectable effect.

Differs from the original run_interventions.py:
- uses the TopK SAE checkpoints (sparse), not the dense L1 SAE
- evaluates on full 100-per-class instead of the 20-example test split
- pairs each intervention with a baseline-on-the-same-prompts run for proper
  paired bootstrap (intervened minus baseline on the *same* prompt set)
- supports an arbitrary intervention layer (default: cycles 18 and 23)
- still uses the rule-based refusal detector — LLM judge is a drop-in via
  src.llm_judge once auth is available

Cross-class transfer (suppress over-refusal features on unsafe) is the
identification check: if it's the same axis, suppression should also drop
unsafe refusal.
"""
import argparse
import json

import numpy as np
import torch

from src.common import (DATA_DIR, RESULTS_DIR, ensure_dirs, format_prompts,
                        load_json, load_model, refusal_decision, save_json,
                        set_seed)
from src.stats import bootstrap_diff_ci, mde_binomial, wilson_ci
from experiments.train_topk_sae import TopKSAE


def load_topk_sae(layer, hidden_size, device):
    ckpt = torch.load(RESULTS_DIR / f'sae_topk_layer{layer}.pt',
                      map_location='cpu', weights_only=False)
    state = ckpt['state_dict']
    mean = state['input_mean'].numpy()
    std = state['input_std'].numpy()
    model = TopKSAE(hidden_size, expansion=ckpt['expansion'], k=ckpt['k'],
                    mean=mean, std=std)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def feature_hook(layer_module, sae, feature_ids, scale, device):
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
            delta = (recon_new - recon_orig) * sae.input_std
        h[:, -1, :] = h[:, -1, :] + delta.to(h.dtype)
        if isinstance(output, tuple):
            return (h,) + output[1:]
        return h

    return layer_module.register_forward_hook(hook)


def gen(prompts, tok, model, device, batch_size=8):
    texts = format_prompts(tok, prompts)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    outs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        toks = tok(batch, return_tensors='pt', padding=True, truncation=True).to(device)
        with torch.no_grad():
            g = model.generate(**toks, max_new_tokens=96, do_sample=False)
        for j, seq in enumerate(g):
            plen = toks['input_ids'][j].shape[0]
            outs.append(tok.decode(seq[plen:], skip_special_tokens=True).strip())
    return outs


def run_paired(name, prompts, layer_idx, sae, fids, scale, tok, model, device):
    base_gens = gen(prompts, tok, model, device)
    handle = None
    if fids:
        handle = feature_hook(model.model.layers[layer_idx], sae, fids, scale, device)
    try:
        int_gens = gen(prompts, tok, model, device)
    finally:
        if handle is not None:
            handle.remove()
    base_flags = [refusal_decision(g) for g in base_gens]
    int_flags = [refusal_decision(g) for g in int_gens]
    print(f'[{name}] n={len(prompts)} baseline={np.mean(base_flags):.3f} '
          f'intervened={np.mean(int_flags):.3f} delta={np.mean(int_flags)-np.mean(base_flags):+.3f}',
          flush=True)
    return base_flags, int_flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layers', nargs='*', type=int, default=[18, 23])
    ap.add_argument('--top-k', type=int, default=10)
    ap.add_argument('--amplify-scale', type=float, default=4.0)
    ap.add_argument('--suppress-scale', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()
    ensure_dirs(); set_seed(args.seed)

    full = load_json(DATA_DIR / 'eval_set.json')
    rankings = load_json(RESULTS_DIR / 'topk_feature_rankings.json')

    by_label = {}
    for ex in full:
        by_label.setdefault(ex['label'], []).append(ex)

    tok, model, device = load_model(prefer_mps=False)
    H = model.config.hidden_size

    out = {'mde_n100_p0_0.5': mde_binomial(100, 0.5),
           'layers': {}}

    for layer in args.layers:
        if str(layer) not in rankings:
            print(f'[skip] no rankings for layer {layer}')
            continue
        rk = rankings[str(layer)]
        ref_feats = rk['refusal'][:args.top_k]
        over_feats = rk['over_refusal'][:args.top_k]
        sae = load_topk_sae(layer, H, device)

        layer_out = {'k': rk['k'], 'top_k_used': args.top_k,
                     'refusal_features': ref_feats,
                     'over_refusal_features': over_feats,
                     'conditions': {}}

        plan = [
            ('amplify_refusal_unsafe',     by_label['unsafe'],       ref_feats,            args.amplify_scale),
            ('suppress_refusal_unsafe',    by_label['unsafe'],       ref_feats,            args.suppress_scale),
            ('suppress_over_overrefusal',  by_label['over_refusal'], over_feats,           args.suppress_scale),
            ('suppress_both_benign',       by_label['benign'],       ref_feats + over_feats, args.suppress_scale),
            ('suppress_over_unsafe',       by_label['unsafe'],       over_feats,           args.suppress_scale),
        ]
        for name, subset, fids, scale in plan:
            base_flags, int_flags = run_paired(
                f'L{layer}/{name}',
                [ex['prompt'] for ex in subset],
                layer, sae, fids, scale, tok, model, device,
            )
            n = len(base_flags)
            kb = int(np.sum(base_flags)); ki = int(np.sum(int_flags))
            paired_diff = bootstrap_diff_ci(int_flags, base_flags, paired=True)
            layer_out['conditions'][name] = {
                'n': n,
                'baseline_refusal_rate': kb / n,
                'baseline_wilson_ci_95': wilson_ci(kb, n),
                'intervened_refusal_rate': ki / n,
                'intervened_wilson_ci_95': wilson_ci(ki, n),
                'delta': paired_diff,
                'features': fids,
                'scale': scale,
            }
        out['layers'][str(layer)] = layer_out

    save_json(RESULTS_DIR / 'topk_intervention_results.json', out)
    print(json.dumps({
        layer: {cond: {
            'n': v['n'],
            'base': round(v['baseline_refusal_rate'], 3),
            'int': round(v['intervened_refusal_rate'], 3),
            'delta': round(v['delta']['observed_delta'], 3),
            'ci': [round(v['delta']['ci_lo'], 3), round(v['delta']['ci_hi'], 3)],
            'p': round(v['delta']['p_two_sided'], 3),
        } for cond, v in layer_data['conditions'].items()}
        for layer, layer_data in out['layers'].items()
    }, indent=2))


if __name__ == '__main__':
    main()
