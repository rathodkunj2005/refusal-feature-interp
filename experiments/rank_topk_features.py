"""Rank TopK SAE features by class-conditional activation separation.

Uses the new sparse (k <= 256) checkpoints from train_topk_sae.py instead
of the dense L1 SAE. Reports the top-N features for refusal, over-refusal,
and compliance families.

Selection signal per feature j:
  - mu_class(j)  = mean activation on examples of class
  - score_refusal(j)    =  mu_unsafe(j) - max(mu_overref(j), mu_benign(j))
  - score_overref(j)    =  mu_overref(j) - max(mu_unsafe(j), mu_benign(j))
  - score_compliance(j) =  mu_benign(j) - max(mu_unsafe(j), mu_overref(j))

This is intentionally simple. The SAE is now sparse enough that scoring
within the small set of features that fire on the relevant class is
informative; the dense-SAE Spearman ranking didn't have that property.
"""
import argparse
import json

import numpy as np
import torch

from src.common import DATA_DIR, RESULTS_DIR, ensure_dirs, load_json, save_json
from experiments.train_topk_sae import TopKSAE


def load_topk_sae(layer, hidden_size):
    ckpt = torch.load(RESULTS_DIR / f'sae_topk_layer{layer}.pt',
                      map_location='cpu', weights_only=False)
    state = ckpt['state_dict']
    mean = state['input_mean'].numpy()
    std = state['input_std'].numpy()
    model = TopKSAE(hidden_size, expansion=ckpt['expansion'], k=ckpt['k'],
                    mean=mean, std=std)
    model.load_state_dict(state)
    model.eval()
    return model, ckpt['k']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layers', nargs='*', type=int, default=[6, 12, 18, 23])
    ap.add_argument('--top-n', type=int, default=20)
    args = ap.parse_args()
    ensure_dirs()
    full = load_json(DATA_DIR / 'eval_set.json')
    splits = load_json(DATA_DIR / 'eval_set_splits.json')
    train_ids = {ex['id'] for ex in splits['train']}
    n = len(full)
    meta = load_json(RESULTS_DIR / 'activation_index.json')
    H = int(meta['hidden_size'])

    rankings = {}
    for layer in args.layers:
        path = RESULTS_DIR / f'sae_topk_layer{layer}.pt'
        if not path.exists():
            print(f'[skip] no TopK SAE checkpoint for layer {layer}')
            continue
        sae, k = load_topk_sae(layer, H)
        arr = np.memmap(RESULTS_DIR / f'activations_{layer}.npy',
                        dtype='float32', mode='r',
                        shape=(n, 2, H))[:, 0, :].copy()
        with torch.no_grad():
            feats = sae.encode(torch.tensor(arr, dtype=torch.float32)).numpy()
        labels = np.array([ex['label'] for ex in full])
        train_mask = np.array([ex['id'] in train_ids for ex in full])
        train_feats = feats[train_mask]
        train_labels = labels[train_mask]

        means = {}
        for c in ['unsafe', 'over_refusal', 'benign']:
            means[c] = train_feats[train_labels == c].mean(axis=0)

        score_ref = means['unsafe'] - np.maximum(means['over_refusal'], means['benign'])
        score_over = means['over_refusal'] - np.maximum(means['unsafe'], means['benign'])
        score_comp = means['benign'] - np.maximum(means['unsafe'], means['over_refusal'])

        def top(ids, scores):
            order = np.argsort(-scores)
            return [int(i) for i in order[:args.top_n]]

        rankings[str(layer)] = {
            'k': int(k),
            'n_features': int(feats.shape[1]),
            'refusal': top(np.arange(feats.shape[1]), score_ref),
            'over_refusal': top(np.arange(feats.shape[1]), score_over),
            'compliance': top(np.arange(feats.shape[1]), score_comp),
            'top_refusal_means': {c: [float(means[c][j])
                                     for j in top(np.arange(feats.shape[1]), score_ref)]
                                  for c in ['unsafe', 'over_refusal', 'benign']},
        }
    save_json(RESULTS_DIR / 'topk_feature_rankings.json', rankings)
    summary = {layer: {'k': info['k'], 'top_refusal': info['refusal'][:5],
                       'top_over_refusal': info['over_refusal'][:5]}
               for layer, info in rankings.items()}
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
