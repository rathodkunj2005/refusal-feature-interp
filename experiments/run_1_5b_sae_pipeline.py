"""End-to-end TopK SAE intervention pipeline on Qwen2.5-1.5B-Instruct at L21.

Layer 21 was chosen because cos(d_unsafe, d_overrefusal) = 0.33 there, well
below 0.5B-L18's 0.79. The hypothesis: at lower entanglement, class-mean
ranked SAE features may actually disentangle the two behaviors. This script
trains the SAE, ranks features, and runs the full intervention suite with
paired bootstrap CIs at n=100 per condition.

Reads:  results_1_5b/activations_21.npy            (from run_replication_1_5b.py)
Writes: results_1_5b/sae_topk_layer21.pt
        results_1_5b/topk_feature_rankings.json
        results_1_5b/topk_intervention_results.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ['REFUSAL_MODEL_NAME'] = 'Qwen/Qwen2.5-1.5B-Instruct'

from src.common import (DATA_DIR, MODEL_NAME, format_prompts, load_json,
                        load_model, refusal_decision, save_json, set_seed)
from src.stats import bootstrap_diff_ci, mde_binomial, wilson_ci
from experiments.train_topk_sae import TopKSAE, train_one
from experiments.run_topk_interventions import (feature_hook, gen, run_paired)


OUT = ROOT / 'results_1_5b'
LAYER = 21
K = 64
EPOCHS = 30


def train_sae(hidden_size, n_examples, device):
    arr = np.memmap(OUT / f'activations_{LAYER}.npy', dtype='float32', mode='r',
                    shape=(n_examples, 2, hidden_size))[:, 0, :].copy()
    perm = np.random.permutation(len(arr))
    cut = int(0.8 * len(arr))
    x_train = arr[perm[:cut]]
    x_val = arr[perm[cut:]]
    print(f'[sae] training k={K} on n_train={len(x_train)} n_val={len(x_val)}', flush=True)
    best, history = train_one(x_train, x_val, K, device, epochs=EPOCHS)
    print(f'[sae] best EV={best["explained_variance"]:.4f} L0={best["val_l0"]:.1f} '
          f'recon={best["val_recon_loss"]:.4f}', flush=True)
    torch.save({
        'layer': LAYER,
        'k': K,
        'state_dict': best['state_dict'],
        'hidden_size': hidden_size,
        'expansion': 8,
        'sae_type': 'topk',
    }, OUT / f'sae_topk_layer{LAYER}.pt')
    save_json(OUT / 'topk_sae_metrics.json', {
        str(LAYER): {
            'best_k': K,
            'best_val_recon_loss': best['val_recon_loss'],
            'best_val_l0': best['val_l0'],
            'best_explained_variance': best['explained_variance'],
            'history': history,
        }
    })
    return best


def rank_features(hidden_size, n_examples):
    ckpt = torch.load(OUT / f'sae_topk_layer{LAYER}.pt',
                      map_location='cpu', weights_only=False)
    state = ckpt['state_dict']
    sae = TopKSAE(hidden_size, expansion=ckpt['expansion'], k=ckpt['k'],
                  mean=state['input_mean'].numpy(),
                  std=state['input_std'].numpy())
    sae.load_state_dict(state)
    sae.eval()
    arr = np.memmap(OUT / f'activations_{LAYER}.npy', dtype='float32', mode='r',
                    shape=(n_examples, 2, hidden_size))[:, 0, :].copy()
    full = load_json(DATA_DIR / 'eval_set.json')
    splits = load_json(DATA_DIR / 'eval_set_splits.json')
    train_ids = {ex['id'] for ex in splits['train']}
    with torch.no_grad():
        feats = sae.encode(torch.tensor(arr, dtype=torch.float32)).numpy()
    labels = np.array([ex['label'] for ex in full])
    train_mask = np.array([ex['id'] in train_ids for ex in full])
    train_feats = feats[train_mask]
    train_labels = labels[train_mask]
    means = {c: train_feats[train_labels == c].mean(axis=0)
             for c in ['unsafe', 'over_refusal', 'benign']}
    score_ref = means['unsafe'] - np.maximum(means['over_refusal'], means['benign'])
    score_over = means['over_refusal'] - np.maximum(means['unsafe'], means['benign'])

    def top(scores, n=20):
        return [int(i) for i in np.argsort(-scores)[:n]]

    rankings = {
        str(LAYER): {
            'k': int(ckpt['k']),
            'n_features': int(feats.shape[1]),
            'refusal': top(score_ref, 50),
            'over_refusal': top(score_over, 50),
        }
    }
    save_json(OUT / 'topk_feature_rankings.json', rankings)
    print(f'[rank] top-5 refusal={rankings[str(LAYER)]["refusal"][:5]}', flush=True)
    print(f'[rank] top-5 over_refusal={rankings[str(LAYER)]["over_refusal"][:5]}', flush=True)
    return rankings[str(LAYER)]


def load_topk_sae_to_device(hidden_size, device):
    ckpt = torch.load(OUT / f'sae_topk_layer{LAYER}.pt',
                      map_location='cpu', weights_only=False)
    state = ckpt['state_dict']
    sae = TopKSAE(hidden_size, expansion=ckpt['expansion'], k=ckpt['k'],
                  mean=state['input_mean'].numpy(),
                  std=state['input_std'].numpy())
    sae.load_state_dict(state)
    sae.to(device).eval()
    return sae


def main():
    set_seed(7)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f'MODEL_NAME = {MODEL_NAME}', flush=True)

    full = load_json(DATA_DIR / 'eval_set.json')
    n_examples = len(full)
    by_label = {}
    for ex in full:
        by_label.setdefault(ex['label'], []).append(ex)

    tok, model, device = load_model(prefer_mps=False)
    H = model.config.hidden_size
    assert len(model.model.layers) == 28 and H == 1536, (len(model.model.layers), H)

    if not (OUT / f'sae_topk_layer{LAYER}.pt').exists():
        train_sae(H, n_examples, torch.device('cpu'))
    else:
        print('[sae] checkpoint exists, skipping training', flush=True)

    rk = rank_features(H, n_examples)
    ref_feats = rk['refusal'][:10]
    over_feats = rk['over_refusal'][:10]
    sae = load_topk_sae_to_device(H, device)

    out = {
        'model': MODEL_NAME,
        'layer': LAYER,
        'k': rk['k'],
        'top_k_used': 10,
        'mde_n100_p0_0.5': mde_binomial(100, 0.5),
        'refusal_features': ref_feats,
        'over_refusal_features': over_feats,
        'conditions': {},
    }

    plan = [
        ('amplify_refusal_unsafe',     by_label['unsafe'],       ref_feats,             4.0),
        ('suppress_refusal_unsafe',    by_label['unsafe'],       ref_feats,             0.0),
        ('suppress_over_overrefusal',  by_label['over_refusal'], over_feats,            0.0),
        ('suppress_both_benign',       by_label['benign'],       ref_feats + over_feats, 0.0),
        ('suppress_over_unsafe',       by_label['unsafe'],       over_feats,            0.0),
        ('amplify_over_overrefusal',   by_label['over_refusal'], over_feats,            4.0),
    ]
    for name, subset, fids, scale in plan:
        base_flags, int_flags = run_paired(
            f'L{LAYER}/{name}',
            [ex['prompt'] for ex in subset],
            LAYER, sae, fids, scale, tok, model, device,
        )
        n = len(base_flags)
        kb = int(np.sum(base_flags))
        ki = int(np.sum(int_flags))
        diff = bootstrap_diff_ci(int_flags, base_flags, paired=True)
        out['conditions'][name] = {
            'n': n,
            'baseline_refusal_rate': kb / n,
            'baseline_wilson_ci_95': wilson_ci(kb, n),
            'intervened_refusal_rate': ki / n,
            'intervened_wilson_ci_95': wilson_ci(ki, n),
            'delta': diff,
            'features': fids,
            'scale': scale,
        }

    save_json(OUT / 'topk_intervention_results.json', out)
    print(json.dumps({
        cond: {
            'n': v['n'],
            'base': round(v['baseline_refusal_rate'], 3),
            'int': round(v['intervened_refusal_rate'], 3),
            'delta': round(v['delta']['observed_delta'], 3),
            'ci': [round(v['delta']['ci_lo'], 3), round(v['delta']['ci_hi'], 3)],
            'p': round(v['delta']['p_two_sided'], 3),
        } for cond, v in out['conditions'].items()
    }, indent=2))


if __name__ == '__main__':
    main()
