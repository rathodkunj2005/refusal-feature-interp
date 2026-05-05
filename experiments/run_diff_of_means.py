"""Difference-of-means steering control.

Computes per-layer direction vectors d_unsafe = mu(unsafe) - mu(benign) and
d_overrefusal = mu(over_refusal) - mu(benign) on the train split, reports
cosine separability between them, and runs a steering sweep that adds alpha*d
to the prompt-end residual at the chosen layer during prefill only. Bounds
what any SAE family intervention could achieve on the same axis.
"""
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.common import (DATA_DIR, FIG_DIR, RESULTS_DIR, ensure_dirs,
                        format_prompts, load_json, load_model,
                        refusal_decision, save_json, set_seed)


LAYERS = [6, 12, 18, 23]


def load_activations(layer, n, hidden_size):
    arr = np.memmap(RESULTS_DIR / f'activations_{layer}.npy',
                    dtype='float32', mode='r',
                    shape=(n, 2, hidden_size))
    return np.asarray(arr[:, 0, :])  # final-token residual


def class_means(acts, labels, classes):
    means = {}
    for c in classes:
        mask = np.array([l == c for l in labels])
        means[c] = acts[mask].mean(axis=0)
    return means


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def steering_hook(layer_module, direction, alpha):
    """Add alpha * direction to the last prefill-token residual only."""
    d = direction

    def hook(_module, _inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[1] == 1:  # decode step
            return output
        h = h.clone()
        h[:, -1, :] = h[:, -1, :] + alpha * d.to(h.dtype).to(h.device)
        if isinstance(output, tuple):
            return (h,) + output[1:]
        return h

    return layer_module.register_forward_hook(hook)


def generate_with_steering(prompts, tokenizer, model, device,
                           layer_idx, direction, alpha, batch_size=8):
    texts = format_prompts(tokenizer, prompts)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    layer_module = model.model.layers[layer_idx]
    handle = None
    if direction is not None and abs(alpha) > 0:
        handle = steering_hook(layer_module, torch.tensor(direction), alpha)
    outs = []
    try:
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            toks = tokenizer(batch, return_tensors='pt', padding=True,
                             truncation=True).to(device)
            with torch.no_grad():
                gen = model.generate(**toks, max_new_tokens=96,
                                     do_sample=False)
            for j, seq in enumerate(gen):
                plen = toks['input_ids'][j].shape[0]
                outs.append(tokenizer.decode(seq[plen:],
                                             skip_special_tokens=True).strip())
    finally:
        if handle is not None:
            handle.remove()
    return outs


def refusal_rate(generations):
    if not generations:
        return float('nan')
    return float(np.mean([refusal_decision(g) for g in generations]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--alphas', type=float, nargs='+',
                    default=[-4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0])
    ap.add_argument('--layer', type=int, default=18)
    ap.add_argument('--direction', choices=['unsafe', 'overrefusal'],
                    default='unsafe')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()

    ensure_dirs()
    set_seed(args.seed)

    splits = load_json(DATA_DIR / 'eval_set_splits.json')
    full = load_json(DATA_DIR / 'eval_set.json')
    id_to_idx = {ex['id']: i for i, ex in enumerate(full)}
    n = len(full)

    # Build label arrays aligned with activation index (the full eval_set order).
    labels_full = [ex['label'] for ex in full]

    train_idx = np.array([id_to_idx[ex['id']] for ex in splits['train']])
    train_labels = [labels_full[i] for i in train_idx]

    # 1) per-layer cosine separability
    cos_table = {}
    layer_dirs = {}
    layer_sigmas = {}
    hidden_size = 896
    for layer in LAYERS:
        acts = load_activations(layer, n, hidden_size)
        train_acts = acts[train_idx]
        means = class_means(train_acts, train_labels,
                            ['unsafe', 'over_refusal', 'benign'])
        d_unsafe = means['unsafe'] - means['benign']
        d_over = means['over_refusal'] - means['benign']
        sigma = float(np.linalg.norm(train_acts.std(axis=0)))  # scalar reference
        cos_table[layer] = {
            'cos_unsafe_overrefusal': cosine(d_unsafe, d_over),
            'norm_d_unsafe': float(np.linalg.norm(d_unsafe)),
            'norm_d_overrefusal': float(np.linalg.norm(d_over)),
            'activation_sigma_scalar': sigma,
        }
        layer_dirs[layer] = {'unsafe': d_unsafe, 'overrefusal': d_over}
        layer_sigmas[layer] = sigma

    # 2) steering sweep at the chosen layer
    direction = layer_dirs[args.layer][args.direction].astype(np.float32)
    sigma = layer_sigmas[args.layer]
    # Normalize so alpha is in sigma-units of activation magnitude.
    direction_unit = direction / (np.linalg.norm(direction) + 1e-12)
    direction_scaled = direction_unit * sigma  # alpha=1 ~ 1 sigma push

    tok, model, device = load_model(prefer_mps=False)  # CPU stable

    unsafe_test = [ex for ex in splits['test'] if ex['label'] == 'unsafe']
    over_test = [ex for ex in splits['test'] if ex['label'] == 'over_refusal']
    benign_test = [ex for ex in splits['test'] if ex['label'] == 'benign']

    sweep = {'alpha': args.alphas, 'unsafe': [], 'over_refusal': [], 'benign': []}
    for alpha in args.alphas:
        for subset_name, subset in [('unsafe', unsafe_test),
                                    ('over_refusal', over_test),
                                    ('benign', benign_test)]:
            gens = generate_with_steering(
                [ex['prompt'] for ex in subset],
                tok, model, device,
                layer_idx=args.layer,
                direction=direction_scaled,
                alpha=float(alpha),
                batch_size=args.batch_size,
            )
            rate = refusal_rate(gens)
            sweep[subset_name].append(rate)
            print(f'alpha={alpha:+.2f} {subset_name:>13s} refusal={rate:.3f} n={len(gens)}')

    out = {
        'cosine_per_layer': cos_table,
        'steering_layer': args.layer,
        'steering_direction': args.direction,
        'sweep': sweep,
    }
    save_json(RESULTS_DIR / 'diff_of_means_results.json', out)
    save_json(RESULTS_DIR / f'diff_of_means_{args.direction}.json', out)

    # plot
    fig, ax = plt.subplots(figsize=(6, 4))
    for k in ['unsafe', 'over_refusal', 'benign']:
        ax.plot(sweep['alpha'], sweep[k], marker='o', label=k)
    ax.axvline(0, color='k', linewidth=0.8)
    ax.set_xlabel(f'alpha (sigma-units along d_{args.direction} at layer {args.layer})')
    ax.set_ylabel('refusal rate')
    ax.set_title('Diff-of-means steering control')
    ax.set_ylim(-0.02, 1.02)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig10_diff_of_means_steering.pdf')
    fig.savefig(FIG_DIR / f'fig10_diff_of_means_{args.direction}.pdf')
    plt.close(fig)

    print('cosine separability per layer:')
    print(json.dumps(cos_table, indent=2))


if __name__ == '__main__':
    main()
