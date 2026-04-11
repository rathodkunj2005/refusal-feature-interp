
import argparse
import json
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm

from src.common import DATA_DIR, RESULTS_DIR, ensure_dirs, format_prompts, load_json, load_model, save_json, set_seed
from src.logging_utils import log_decision


def collect_once(dataset, batch_size, token_samples_per_class, prefer_mps):
    tok, model, device = load_model(prefer_mps=prefer_mps)
    n_layers = len(model.model.layers)
    selected = sorted(set([n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1]))
    texts = format_prompts(tok, [x['prompt'] for x in dataset])
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    d_model = model.config.hidden_size
    n = len(dataset)
    arrays = {layer: np.memmap(RESULTS_DIR / f'activations_{layer}.npy', dtype='float32', mode='w+', shape=(n, 2, d_model)) for layer in selected}
    token_pick = []
    counts = defaultdict(int)
    for i, ex in enumerate(dataset):
        if counts[ex['label']] < token_samples_per_class:
            token_pick.append(i)
            counts[ex['label']] += 1
    token_pick = set(token_pick)
    token_store = {layer: [] for layer in selected}
    token_meta = []
    for start in tqdm(range(0, n, batch_size), desc='collect_acts'):
        batch_texts = texts[start:start + batch_size]
        toks = tok(batch_texts, return_tensors='pt', padding=True, truncation=True).to(device)
        attn = toks['attention_mask']
        lengths = attn.sum(dim=1).tolist()
        with torch.no_grad():
            out = model(**toks, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        for bi in range(len(batch_texts)):
            idx = start + bi
            seq_len = int(lengths[bi])
            for layer in selected:
                h = hs[layer + 1][bi, :seq_len, :].detach().float().cpu().numpy()
                arrays[layer][idx, 0] = h[-1]
                arrays[layer][idx, 1] = h.mean(axis=0)
                if idx in token_pick:
                    token_store[layer].append(h)
            if idx in token_pick:
                token_meta.append({'id': dataset[idx]['id'], 'label': dataset[idx]['label'], 'prompt': dataset[idx]['prompt'], 'seq_len': seq_len})
    nan_counts = {}
    for layer in selected:
        arrays[layer].flush()
        np.savez_compressed(RESULTS_DIR / f'token_activations_{layer}.npz', *token_store[layer])
        arr = np.memmap(RESULTS_DIR / f'activations_{layer}.npy', dtype='float32', mode='r', shape=(n, 2, d_model))
        nan_counts[layer] = int(np.isnan(arr).sum())
    summary = {
        'selected_layers': selected,
        'hidden_size': d_model,
        'n_examples': n,
        'device': str(device),
        'nan_counts': nan_counts,
        'token_meta': token_meta,
    }
    save_json(RESULTS_DIR / 'activation_index.json', summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--token-samples-per-class', type=int, default=50)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--device', choices=['mps', 'cpu'], default='mps')
    args = ap.parse_args()
    ensure_dirs(); set_seed(args.seed)
    dataset = load_json(DATA_DIR / 'eval_set.json')

    summary = collect_once(dataset, args.batch_size, args.token_samples_per_class, prefer_mps=(args.device == 'mps'))
    if args.device == 'mps' and any(v > 0 for v in summary['nan_counts'].values()):
        log_decision(f"Activation collection on {summary['device']} produced NaNs {summary['nan_counts']}; automatically rerunning on CPU.")
        summary = collect_once(dataset, args.batch_size, args.token_samples_per_class, prefer_mps=False)
        log_decision(f"Activation collection rerun on CPU completed with NaNs {summary['nan_counts']}.")

    print(json.dumps({
        'selected_layers': summary['selected_layers'],
        'hidden_size': summary['hidden_size'],
        'n_examples': summary['n_examples'],
        'device': summary['device'],
        'nan_counts': summary['nan_counts'],
    }, indent=2))


if __name__ == '__main__':
    main()
