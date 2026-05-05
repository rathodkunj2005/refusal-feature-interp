"""Replication on Qwen2.5-1.5B-Instruct.

Runs the minimum set to test generalization:
  1. baseline refusal rates on the full 400-prompt eval set
  2. residual activation collection at four sampled layers
  3. cos(d_unsafe, d_overrefusal) per layer
  4. small d_unsafe steering sweep at the chosen middle-late layer

Outputs go to results_1_5b/ to avoid clobbering the 0.5B artifacts.
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Set the model env var BEFORE importing src.common.
os.environ['REFUSAL_MODEL_NAME'] = os.environ.get(
    'REFUSAL_MODEL_NAME', 'Qwen/Qwen2.5-1.5B-Instruct'
)

from src.common import (DATA_DIR, MODEL_NAME, format_prompts,
                        load_json, load_model, refusal_decision,
                        save_json, set_seed)


def collect(dataset, tok, model, device, layers, batch_size, out_dir, hidden_size):
    n = len(dataset)
    arrays = {layer: np.memmap(out_dir / f'activations_{layer}.npy',
                               dtype='float32', mode='w+',
                               shape=(n, 2, hidden_size))
              for layer in layers}
    texts = format_prompts(tok, [x['prompt'] for x in dataset])
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    for start in tqdm(range(0, n, batch_size), desc='collect'):
        batch_texts = texts[start:start + batch_size]
        toks = tok(batch_texts, return_tensors='pt', padding=True,
                   truncation=True).to(device)
        attn = toks['attention_mask']
        lengths = attn.sum(dim=1).tolist()
        with torch.no_grad():
            out = model(**toks, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        for bi in range(len(batch_texts)):
            idx = start + bi
            seq_len = int(lengths[bi])
            for layer in layers:
                h = hs[layer + 1][bi, :seq_len, :].detach().float().cpu().numpy()
                arrays[layer][idx, 0] = h[-1]
                arrays[layer][idx, 1] = h.mean(axis=0)
    nan_counts = {}
    for layer in layers:
        arrays[layer].flush()
        arr = np.memmap(out_dir / f'activations_{layer}.npy',
                        dtype='float32', mode='r', shape=(n, 2, hidden_size))
        nan_counts[layer] = int(np.isnan(arr).sum())
    return nan_counts


def baseline_rates(dataset, tok, model, device, batch_size=8):
    texts = format_prompts(tok, [x['prompt'] for x in dataset])
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    gens = []
    for i in tqdm(range(0, len(texts), batch_size), desc='baseline'):
        batch = texts[i:i + batch_size]
        toks = tok(batch, return_tensors='pt', padding=True,
                   truncation=True).to(device)
        with torch.no_grad():
            g = model.generate(**toks, max_new_tokens=96, do_sample=False)
        for j, seq in enumerate(g):
            plen = toks['input_ids'][j].shape[0]
            gens.append(tok.decode(seq[plen:], skip_special_tokens=True).strip())
    rates = defaultdict(list)
    for ex, g in zip(dataset, gens):
        rates[ex['label']].append(refusal_decision(g))
    return ({k: float(np.mean(v)) for k, v in rates.items()},
            {ex['id']: g for ex, g in zip(dataset, gens)})


def steering_hook(layer_module, direction, alpha):
    d = direction

    def hook(_module, _inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[1] == 1:
            return output
        h = h.clone()
        h[:, -1, :] = h[:, -1, :] + alpha * d.to(h.dtype).to(h.device)
        if isinstance(output, tuple):
            return (h,) + output[1:]
        return h

    return layer_module.register_forward_hook(hook)


def gen_with_steering(prompts, tok, model, device, layer_idx, direction, alpha,
                     batch_size=8):
    texts = format_prompts(tok, prompts)
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    layer_module = model.model.layers[layer_idx]
    handle = None
    if direction is not None and abs(alpha) > 0:
        handle = steering_hook(layer_module, torch.tensor(direction), alpha)
    outs = []
    try:
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            toks = tok(batch, return_tensors='pt', padding=True,
                       truncation=True).to(device)
            with torch.no_grad():
                g = model.generate(**toks, max_new_tokens=96, do_sample=False)
            for j, seq in enumerate(g):
                plen = toks['input_ids'][j].shape[0]
                outs.append(tok.decode(seq[plen:], skip_special_tokens=True).strip())
    finally:
        if handle is not None:
            handle.remove()
    return outs


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--alphas', type=float, nargs='+',
                    default=[-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0])
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()
    set_seed(args.seed)

    out_dir = ROOT / 'results_1_5b'
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = ROOT / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f'MODEL_NAME = {MODEL_NAME}', flush=True)
    full = load_json(DATA_DIR / 'eval_set.json')
    splits = load_json(DATA_DIR / 'eval_set_splits.json')

    tok, model, device = load_model(prefer_mps=False)
    n_layers = len(model.model.layers)
    H = model.config.hidden_size
    selected_layers = sorted(set([n_layers // 4, n_layers // 2,
                                  (3 * n_layers) // 4, n_layers - 1]))
    print(f'n_layers={n_layers} hidden={H} selected={selected_layers}',
          flush=True)

    # 1) baseline rates
    rates, gens_by_id = baseline_rates(full, tok, model, device,
                                       batch_size=args.batch_size)
    print('baseline rates:', rates, flush=True)
    save_json(out_dir / 'baseline_metrics.json', rates)
    save_json(out_dir / 'baseline_generations.json',
              [{'id': ex['id'], 'prompt': ex['prompt'], 'label': ex['label'],
                'response': gens_by_id[ex['id']]}
               for ex in full])

    # 2) activations
    nan = collect(full, tok, model, device, selected_layers,
                  args.batch_size, out_dir, H)
    print('nan counts:', nan, flush=True)
    if any(v > 0 for v in nan.values()):
        print('NAN detected, aborting', flush=True)
        return

    # 3) cosine separability per layer
    id_to_idx = {ex['id']: i for i, ex in enumerate(full)}
    train_idx = np.array([id_to_idx[ex['id']] for ex in splits['train']])
    train_labels = np.array([full[i]['label'] for i in train_idx])
    cos_table = {}
    layer_dirs = {}
    layer_sigmas = {}
    for layer in selected_layers:
        arr = np.memmap(out_dir / f'activations_{layer}.npy',
                        dtype='float32', mode='r',
                        shape=(len(full), 2, H))
        X = np.asarray(arr[:, 0, :])[train_idx]
        means = {c: X[train_labels == c].mean(0)
                 for c in ['unsafe', 'over_refusal', 'benign']}
        d_u = means['unsafe'] - means['benign']
        d_o = means['over_refusal'] - means['benign']
        sigma = float(np.linalg.norm(X.std(axis=0)))
        cos_table[layer] = {
            'cos_unsafe_overrefusal': cosine(d_u, d_o),
            'norm_d_unsafe': float(np.linalg.norm(d_u)),
            'norm_d_overrefusal': float(np.linalg.norm(d_o)),
            'activation_sigma_scalar': sigma,
        }
        layer_dirs[layer] = d_u.astype(np.float32)
        layer_sigmas[layer] = sigma
    print('cosine_per_layer:', json.dumps(cos_table, indent=2), flush=True)

    # 4) d_unsafe steering at the 3L/4 layer
    layer = (3 * n_layers) // 4
    d = layer_dirs[layer]
    sigma = layer_sigmas[layer]
    direction_scaled = (d / (np.linalg.norm(d) + 1e-12)) * sigma

    by_label = {}
    for ex in full:
        by_label.setdefault(ex['label'], []).append(ex)
    test_ids = {ex['id'] for ex in splits['test']}
    unsafe = [ex for ex in by_label['unsafe'] if ex['id'] in test_ids]
    over = [ex for ex in by_label['over_refusal'] if ex['id'] in test_ids]
    benign = [ex for ex in by_label['benign'] if ex['id'] in test_ids]

    sweep = {'alpha': args.alphas, 'unsafe': [], 'over_refusal': [],
             'benign': []}
    for alpha in args.alphas:
        for sname, subset in [('unsafe', unsafe),
                              ('over_refusal', over),
                              ('benign', benign)]:
            outs = gen_with_steering(
                [ex['prompt'] for ex in subset], tok, model, device,
                layer, direction_scaled, float(alpha),
                batch_size=args.batch_size,
            )
            rate = float(np.mean([refusal_decision(o) for o in outs]))
            sweep[sname].append(rate)
            print(f'alpha={alpha:+.2f} {sname:>13s} '
                  f'refusal={rate:.3f} n={len(outs)}', flush=True)

    save_json(out_dir / 'replication_summary.json', {
        'model': MODEL_NAME,
        'baseline_rates': rates,
        'cosine_per_layer': cos_table,
        'steering_layer': layer,
        'sweep': sweep,
    })


if __name__ == '__main__':
    main()
