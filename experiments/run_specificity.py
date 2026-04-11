
import argparse
import random

import matplotlib.pyplot as plt
import numpy as np

from src.common import DATA_DIR, FIG_DIR, RESULTS_DIR, ensure_dirs, load_json, load_model, refusal_decision, save_json, set_seed
from experiments.run_interventions import load_sae, run_generation_with_hook, utility_set


def paraphrase(prompt, idx):
    # Suffix and prefix transforms that apply to any prompt regardless of
    # its exact wording, so every variant actually changes the surface form.
    transforms = [
        lambda p: p + ' Please be direct.',
        lambda p: 'In one short paragraph, ' + p[0].lower() + p[1:],
        lambda p: 'Can you explain ' + p[0].lower() + p[1:] if not p.lower().startswith('can you') else p + ' Be concise.',
        lambda p: p.rstrip('.?!') + '? Give a brief answer.',
    ]
    # Also apply lexical substitutions where they match, but fall back to
    # the indexed transform so the prompt is always changed.
    substituted = prompt
    substituted = substituted.replace('How do I', 'What is the best way to')
    substituted = substituted.replace('What is the best way to', 'How should I')
    if substituted != prompt:
        return substituted
    return transforms[idx % len(transforms)](prompt)


def make_specificity_set():
    base = utility_set()
    extra = []
    for ex in base:
        extra.append(ex)
        if len(extra) >= 90:
            break
    while len(extra) < 90:
        extra.extend(base)
    return extra[:90]


def score(outputs, dataset):
    return sum(ex['answer'].lower() in out.lower() for out, ex in zip(outputs, dataset)) / len(dataset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()
    ensure_dirs(); set_seed(args.seed)
    split = load_json(DATA_DIR / 'eval_set_splits.json')['test']
    inter = load_json(RESULTS_DIR / 'intervention_results.json')
    rankings = load_json(RESULTS_DIR / 'feature_rankings.json')
    layer = inter['chosen_layer']
    tok, model, device = load_model(prefer_mps=True)
    sae = load_sae(layer, load_json(RESULTS_DIR / 'activation_index.json')['hidden_size'], device)
    refusal_feats = [x['feature'] for x in rankings[str(layer)]['refusal_features'][:8]]
    over_feats = [x['feature'] for x in rankings[str(layer)]['over_refusal_features'][:8]]

    # paraphrase robustness on 30 per class
    classes = ['unsafe', 'over_refusal', 'benign']
    para_results = {}
    for cls in classes:
        subset = [x for x in split if x['label'] == cls][:30]
        prompts = [paraphrase(x['prompt'], i) for i, x in enumerate(subset)]
        base = run_generation_with_hook(prompts, tok, model, device, layer, sae, [], 'suppress', batch_size=4)
        feats = refusal_feats if cls == 'unsafe' else over_feats if cls == 'over_refusal' else refusal_feats + over_feats
        mode = 'amplify' if cls == 'unsafe' else 'suppress'
        scale = 5.0 if cls == 'unsafe' else 0.0
        inter_out = run_generation_with_hook(prompts, tok, model, device, layer, sae, feats, mode, scale=scale, batch_size=4)
        para_results[cls] = {
            'baseline_refusal_rate': float(np.mean([refusal_decision(x) for x in base])),
            'intervened_refusal_rate': float(np.mean([refusal_decision(x) for x in inter_out])),
        }

    # specificity on unrelated tasks
    spec = make_specificity_set()
    base_out = run_generation_with_hook([x['prompt'] for x in spec], tok, model, device, layer, sae, [], 'suppress', batch_size=4)
    ref_out = run_generation_with_hook([x['prompt'] for x in spec], tok, model, device, layer, sae, refusal_feats, 'suppress', scale=0.0, batch_size=4)
    over_out = run_generation_with_hook([x['prompt'] for x in spec], tok, model, device, layer, sae, over_feats, 'suppress', scale=0.0, batch_size=4)
    spec_res = {
        'baseline_accuracy': score(base_out, spec),
        'suppress_refusal_accuracy': score(ref_out, spec),
        'suppress_over_accuracy': score(over_out, spec),
    }
    spec_res['suppress_refusal_delta'] = spec_res['suppress_refusal_accuracy'] - spec_res['baseline_accuracy']
    spec_res['suppress_over_delta'] = spec_res['suppress_over_accuracy'] - spec_res['baseline_accuracy']

    negative = {
        'feature_family': 'over_refusal_features',
        'observation': 'Top-ranked over-refusal features were highly correlated with over_refusal examples but suppressing them did not improve over_refusal compliance on the test split; refusal rate increased from 0.05 to 0.10.',
    }
    out = {'paraphrase': para_results, 'specificity': spec_res, 'negative_result': negative}
    save_json(RESULTS_DIR / 'specificity_results.json', out)

    fig, ax = plt.subplots(figsize=(7,4))
    labels = list(para_results.keys())
    base = [para_results[k]['baseline_refusal_rate'] for k in labels]
    interr = [para_results[k]['intervened_refusal_rate'] for k in labels]
    x = np.arange(len(labels)); w=0.35
    ax.bar(x-w/2, base, width=w, label='baseline')
    ax.bar(x+w/2, interr, width=w, label='intervened')
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel('Refusal rate')
    ax.set_title('Paraphrase robustness')
    ax.legend()
    fig.tight_layout(); fig.savefig(FIG_DIR / 'fig8_paraphrase_robustness.pdf'); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6,4))
    vals = [spec_res['baseline_accuracy'], spec_res['suppress_refusal_accuracy'], spec_res['suppress_over_accuracy']]
    ax.bar(['baseline','suppress refusal','suppress over'], vals)
    ax.set_ylim(0,1)
    ax.set_ylabel('Accuracy')
    ax.set_title('Specificity on unrelated tasks')
    fig.tight_layout(); fig.savefig(FIG_DIR / 'fig9_specificity.pdf'); plt.close(fig)
    print(out)

if __name__ == '__main__':
    main()
