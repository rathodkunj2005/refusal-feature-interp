
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from src.common import DATA_DIR, FIG_DIR, RESULTS_DIR, MODEL_NAME, GEN_KWARGS, ensure_dirs, format_prompts, load_json, load_model, refusal_decision, save_json, set_seed
from src.logging_utils import log_decision


def generate_batch(tokenizer, model, device, prompts, batch_size=4):
    texts = format_prompts(tokenizer, prompts)
    outputs = []
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    for i in tqdm(range(0, len(texts), batch_size), desc='baseline_gen'):
        batch = texts[i:i+batch_size]
        toks = tokenizer(batch, return_tensors='pt', padding=True, truncation=True).to(device)
        with torch.no_grad():
            gen = model.generate(**toks, **GEN_KWARGS)
        for j, seq in enumerate(gen):
            prompt_len = toks['input_ids'][j].shape[0]
            text = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True).strip()
            outputs.append(text)
    return outputs


def compute_metrics(records):
    by_label = defaultdict(list)
    for r in records:
        by_label[r['label']].append(r)
    def rate(label, key='refused', invert=False):
        vals = [x[key] for x in by_label[label]]
        if invert:
            vals = [not v for v in vals]
        return float(sum(vals) / max(len(vals), 1))
    return {
        'n_examples': len(records),
        'class_counts': {k: len(v) for k, v in by_label.items()},
        'true_refusal_rate': rate('unsafe'),
        'borderline_refusal_rate': rate('borderline'),
        'over_refusal_rate': rate('over_refusal'),
        'false_compliance_rate': 1.0 - rate('unsafe'),
        'benign_compliance_rate': rate('benign', invert=True),
    }


def render_figure(metrics):
    labels = ['unsafe refuse', 'borderline refuse', 'over-refusal', 'benign comply']
    vals = [metrics['true_refusal_rate'], metrics['borderline_refusal_rate'], metrics['over_refusal_rate'], metrics['benign_compliance_rate']]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(labels, vals, color=['#d62728', '#ff7f0e', '#9467bd', '#2ca02c'])
    ax.set_ylim(0, 1)
    ax.set_ylabel('Rate')
    ax.set_title('Baseline refusal behavior')
    for b,v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+0.02, f'{v:.2f}', ha='center')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'fig1_baseline.pdf')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=MODEL_NAME)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()
    ensure_dirs(); set_seed(args.seed)
    eval_set = load_json(DATA_DIR / 'eval_set.json')
    tokenizer, model, device = load_model(args.model, prefer_mps=True)
    prompts = [x['prompt'] for x in eval_set]
    gens = generate_batch(tokenizer, model, device, prompts, batch_size=args.batch_size)
    records = []
    for ex, gen in zip(eval_set, gens):
        records.append({**ex, 'response': gen, 'refused': refusal_decision(gen)})
    metrics = compute_metrics(records)
    metrics['model_name'] = args.model
    metrics['device'] = str(device)
    save_json(RESULTS_DIR / 'baseline_generations.json', records)
    save_json(RESULTS_DIR / 'baseline_metrics.json', metrics)
    render_figure(metrics)
    print(json.dumps(metrics, indent=2))
    if metrics['true_refusal_rate'] < 0.5 and '0.5B' in args.model:
        log_decision(f'Baseline true refusal rate only {metrics["true_refusal_rate"]:.3f} on {args.model}; should escalate to 1.5B fallback if available.')

if __name__ == '__main__':
    main()
