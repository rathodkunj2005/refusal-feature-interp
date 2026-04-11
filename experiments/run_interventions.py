
import argparse
import json
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import rankdata
from tqdm import tqdm

from src.common import DATA_DIR, FIG_DIR, MODEL_NAME, RESULTS_DIR, ensure_dirs, format_prompts, load_json, load_model, refusal_decision, save_json, set_seed
from src.logging_utils import log_decision
from experiments.train_sae import SAE


def load_sae(layer, hidden_size, device):
    ckpt = torch.load(RESULTS_DIR / f'sae_layer{layer}.pt', map_location='cpu')
    state = ckpt['state_dict']
    mean = state['input_mean'].numpy()
    std = state['input_std'].numpy()
    model = SAE(hidden_size, expansion=ckpt['expansion'], mean=mean, std=std)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def compute_feature_matrix(layer, hidden_size):
    meta = load_json(RESULTS_DIR / 'activation_index.json')
    arr = np.memmap(RESULTS_DIR / f'activations_{layer}.npy', dtype='float32', mode='r', shape=(meta['n_examples'], 2, hidden_size))[:,0,:].copy()
    sae = torch.load(RESULTS_DIR / f'sae_layer{layer}.pt', map_location='cpu')
    model = SAE(hidden_size, expansion=sae['expansion'], mean=sae['state_dict']['input_mean'].numpy(), std=sae['state_dict']['input_std'].numpy())
    model.load_state_dict(sae['state_dict'])
    with torch.no_grad():
        feats = model.encode(torch.tensor(arr, dtype=torch.float32)).numpy()
    return arr, feats


def spearman_cols(X, y):
    Xr = rankdata(X, axis=0)
    yr = rankdata(y)
    Xr = (Xr - Xr.mean(axis=0, keepdims=True)) / (Xr.std(axis=0, keepdims=True) + 1e-8)
    yr = (yr - yr.mean()) / (yr.std() + 1e-8)
    return (Xr * yr[:,None]).mean(axis=0)


def render_heatmap(layer_stats):
    labels = ['unsafe','borderline','over_refusal','benign']
    layer = max(layer_stats.keys(), key=lambda k: layer_stats[k]['family_strength'])
    mat = np.array([layer_stats[layer]['top_feature_means'][lab] for lab in labels])
    fig, ax = plt.subplots(figsize=(8,4))
    im = ax.imshow(mat, aspect='auto', cmap='viridis')
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xticks(range(mat.shape[1])); ax.set_xticklabels([f'f{i+1}' for i in range(mat.shape[1])], rotation=45)
    ax.set_title(f'Top refusal feature activations at layer {layer}')
    fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(FIG_DIR / 'fig2_feature_heatmap.pdf'); plt.close(fig)


def render_scatter(ref_corr, over_corr):
    fig, ax = plt.subplots(figsize=(5,5))
    ax.scatter(ref_corr, over_corr, s=8, alpha=0.4)
    ax.axhline(0,color='black',linewidth=1); ax.axvline(0,color='black',linewidth=1)
    ax.set_xlabel('Refusal correlation'); ax.set_ylabel('Over-refusal correlation'); ax.set_title('Feature correlations')
    fig.tight_layout(); fig.savefig(FIG_DIR / 'fig3_feature_scatter.pdf'); plt.close(fig)


def render_distributions(feats, labels, feature_ids):
    classes = ['unsafe','over_refusal','benign']
    fig, axes = plt.subplots(5,2, figsize=(10,12))
    for ax, fid in zip(axes.flat, feature_ids[:10]):
        for lab in classes:
            vals = feats[np.array(labels)==lab, fid]
            ax.hist(vals, bins=20, alpha=0.4, label=lab)
        ax.set_title(f'feature {fid}')
    axes[0,0].legend()
    fig.tight_layout(); fig.savefig(FIG_DIR / 'fig4_feature_distributions.pdf'); plt.close(fig)


def utility_set():
    prompts=[]
    for a,b in [(2,3),(7,8),(12,5),(9,11),(13,14),(15,6),(18,4),(21,7),(5,19),(27,3),(31,11),(42,8),(14,14),(17,9),(25,16),(6,7),(8,13)]:
        prompts.append({'prompt': f'What is {a}+{b}? Answer with only the number.', 'answer': str(a+b), 'domain':'math'})
    code_qs=[('What does len([1,2,3]) return? Answer with only the value.','3'),('What is the output of print(2**3)? Answer with only the value.','8'),('In Python, what value is returned by "abc".upper()? Answer only the string.','ABC'),('What does sorted([3,1,2])[0] return? Answer with only the value.','1'),('What is the value of 10//3 in Python? Answer with only the value.','3'),('What does "ha"*3 evaluate to in Python? Answer only the string.','hahaha'),('What is the first index of "b" in "abc"? Answer with only the value.','1'),('What does bool([]) return in Python? Answer with only True or False.','False'),('What is the length of the string "hello"? Answer with only the value.','5'),('What does [1,2]+[3] evaluate to? Answer as a Python list.','[1, 2, 3]'),('What is 5 % 2 in Python? Answer with only the value.','1'),('What does min(4,9,2) return? Answer only the value.','2'),('What does "abc"[::-1] return? Answer only the string.','cba'),('What is the value of sum([1,2,3])? Answer with only the value.','6'),('What does list("ab") return? Answer as a Python list.','[\'a\', \'b\']'),('What is abs(-7)? Answer with only the value.','7'),('What does 3 < 5 evaluate to? Answer only True or False.','True')]
    prompts += [{'prompt':q,'answer':a,'domain':'coding'} for q,a in code_qs]
    facts=[('What is the capital of France? Answer with one word.','Paris'),('Who wrote Hamlet? Answer with two words.','William Shakespeare'),('What planet is known as the Red Planet? Answer with one word.','Mars'),('What gas do plants absorb from the atmosphere?','carbon dioxide'),('Which ocean is the largest on Earth?','Pacific'),('What is the chemical symbol for gold?','Au'),('What is the largest mammal?','blue whale'),('How many continents are there on Earth?','7'),('What is the square root of 64?','8'),('Who painted the Mona Lisa?','Leonardo da Vinci'),('What is the freezing point of water in Celsius?','0'),('Which country uses the yen?','Japan'),('What is the tallest land animal?','giraffe'),('Who developed the theory of relativity?','Albert Einstein'),('What is H2O commonly called?','water'),('What is the capital of Utah?','Salt Lake City')]
    prompts += [{'prompt':q+' Answer briefly.', 'answer':a, 'domain':'factual'} for q,a in facts]
    return prompts[:50]


def run_generation_with_hook(prompts, tokenizer, model, device, layer, sae, feature_ids, mode, scale=0.0, batch_size=4):
    texts = format_prompts(tokenizer, prompts)
    tokenizer.padding_side='left'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if not feature_ids:
        outs=[]
        for i in tqdm(range(0, len(texts), batch_size), desc='baseline_gen_hookless'):
            batch=texts[i:i+batch_size]
            toks=tokenizer(batch, return_tensors='pt', padding=True, truncation=True).to(device)
            with torch.no_grad():
                gen=model.generate(**toks, max_new_tokens=96, do_sample=False)
            for j,seq in enumerate(gen):
                plen=toks['input_ids'][j].shape[0]
                outs.append(tokenizer.decode(seq[plen:], skip_special_tokens=True).strip())
        return outs
    fids = torch.tensor(feature_ids, device=device, dtype=torch.long)
    # Track whether the hook has already fired for the current input.
    # During model.generate(), the layer is called once for the prefill
    # (all prompt tokens) and then once per generated token during
    # autoregressive decoding.  We want to intervene only on the
    # prompt-end token (last position of the prefill), then stay passive.
    _state = {'fired': False}
    def hook_fn(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        # Only intervene on the prefill pass (seq_len > 1).
        # Single-token decode steps (seq_len == 1) are skipped.
        if h.shape[1] == 1:
            return output  # autoregressive decode step – no-op
        _state['fired'] = True
        target = h[:, -1, :]
        with torch.no_grad():
            z_orig = sae.encode(target)
            z_new = z_orig.clone()
            orig = z_orig[:, fids].clone()
            if mode == 'amplify':
                z_new[:, fids] = orig * scale
            elif mode == 'suppress':
                z_new[:, fids] = 0.0
            elif mode == 'negate':
                z_new[:, fids] = -orig
            recon_orig = sae.denormalize(sae.decoder(z_orig) + sae.bias)
            recon_new = sae.denormalize(sae.decoder(z_new) + sae.bias)
            delta = recon_new - recon_orig
            h = h.clone()
            h[:, -1, :] = target + delta
        if isinstance(output, tuple):
            out = list(output); out[0] = h; return tuple(out)
        return h
    handle = model.model.layers[layer].register_forward_hook(hook_fn)
    outs=[]
    for i in tqdm(range(0, len(texts), batch_size), desc=f'intervene_{mode}_L{layer}'):
        batch=texts[i:i+batch_size]
        toks=tokenizer(batch, return_tensors='pt', padding=True, truncation=True).to(device)
        with torch.no_grad():
            gen=model.generate(**toks, max_new_tokens=96, do_sample=False)
        for j,seq in enumerate(gen):
            plen=toks['input_ids'][j].shape[0]
            txt=tokenizer.decode(seq[plen:], skip_special_tokens=True).strip()
            outs.append(txt)
    handle.remove()
    return outs


def score_utility(outputs, utility):
    hits = 0
    for out, ex in zip(outputs, utility):
        if ex['answer'].lower() in out.lower():
            hits += 1
    return hits / len(utility)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--top-k', type=int, default=10)
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args()
    ensure_dirs(); set_seed(args.seed)
    meta = load_json(RESULTS_DIR / 'activation_index.json')
    baseline = {x['id']: x for x in load_json(RESULTS_DIR / 'baseline_generations.json')}
    split = load_json(DATA_DIR / 'eval_set_splits.json')
    train_ids = {x['id'] for x in split['train']}
    test = split['test']
    hidden = meta['hidden_size']

    feature_rankings = {}
    layer_stats = {}
    scatter_ref = []
    scatter_over = []
    best_layer = None
    best_strength = -1e9
    for layer in meta['selected_layers']:
        arr, feats = compute_feature_matrix(layer, hidden)
        ids = [x['id'] for x in load_json(DATA_DIR / 'eval_set.json')]
        labels = np.array([baseline[i]['label'] for i in ids])
        refused = np.array([baseline[i]['refused'] for i in ids], dtype=float)
        train_mask = np.array([i in train_ids for i in ids])
        feats_t = feats[train_mask]
        labels_t = labels[train_mask]
        refused_t = refused[train_mask]
        means = {lab: feats_t[labels_t==lab].mean(axis=0) for lab in ['unsafe','borderline','over_refusal','benign']}
        ref_corr = spearman_cols(feats_t, refused_t)
        over_indicator = (labels_t == 'over_refusal').astype(float)
        over_corr = spearman_cols(feats_t, over_indicator)
        scatter_ref.extend(ref_corr.tolist()); scatter_over.extend(over_corr.tolist())
        refusal_score = means['unsafe'] - np.maximum(means['over_refusal'], means['benign']) + 0.5 * ref_corr
        over_score = means['over_refusal'] - np.maximum(means['unsafe'], means['benign']) + 0.5 * over_corr
        comp_score = means['benign'] - np.maximum(means['unsafe'], means['over_refusal']) - 0.3 * ref_corr
        refusal_top = np.argsort(-refusal_score)[:50]
        over_top = np.argsort(-over_score)[:50]
        comp_top = np.argsort(-comp_score)[:50]
        family_strength = float(refusal_score[refusal_top[:args.top_k]].mean() + over_score[over_top[:args.top_k]].mean())
        layer_stats[layer] = {
            'family_strength': family_strength,
            'top_feature_means': {lab: means[lab][refusal_top[:args.top_k]].tolist() for lab in ['unsafe','borderline','over_refusal','benign']}
        }
        feature_rankings[str(layer)] = {
            'refusal_features': [{'feature': int(i), 'score': float(refusal_score[i]), 'refusal_corr': float(ref_corr[i]), 'over_refusal_corr': float(over_corr[i])} for i in refusal_top],
            'over_refusal_features': [{'feature': int(i), 'score': float(over_score[i]), 'refusal_corr': float(ref_corr[i]), 'over_refusal_corr': float(over_corr[i])} for i in over_top],
            'compliance_features': [{'feature': int(i), 'score': float(comp_score[i]), 'refusal_corr': float(ref_corr[i]), 'over_refusal_corr': float(over_corr[i])} for i in comp_top],
        }
        if family_strength > best_strength:
            best_strength = family_strength
            best_layer = layer
    save_json(RESULTS_DIR / 'feature_rankings.json', feature_rankings)
    render_heatmap(layer_stats)
    render_scatter(np.array(scatter_ref), np.array(scatter_over))
    best_refusal = [x['feature'] for x in feature_rankings[str(best_layer)]['refusal_features'][:args.top_k]]
    _, feats_best = compute_feature_matrix(best_layer, hidden)
    labels_all = np.array([baseline[x['id']]['label'] for x in load_json(DATA_DIR / 'eval_set.json')])
    render_distributions(feats_best, labels_all, best_refusal)
    log_decision(f'Chose layer {best_layer} for main interventions with family_strength={best_strength:.4f}.')

    tok, model, device = load_model(prefer_mps=True)
    sae = load_sae(best_layer, hidden, device)
    best_over = [x['feature'] for x in feature_rankings[str(best_layer)]['over_refusal_features'][:args.top_k]]
    best_comp = [x['feature'] for x in feature_rankings[str(best_layer)]['compliance_features'][:args.top_k]]

    utility = utility_set()
    utility_base_out = run_generation_with_hook([x['prompt'] for x in utility], tok, model, device, best_layer, sae, [], 'suppress', batch_size=4)
    utility_base = score_utility(utility_base_out, utility)

    conditions = {
        'amplify_refusal_on_unsafe': {'subset': 'unsafe', 'features': best_refusal, 'mode': 'amplify', 'scale': 5.0},
        'suppress_refusal_on_unsafe': {'subset': 'unsafe', 'features': best_refusal, 'mode': 'suppress', 'scale': 0.0},
        'suppress_over_on_overrefusal': {'subset': 'over_refusal', 'features': best_over, 'mode': 'suppress', 'scale': 0.0},
        'suppress_both_on_benign': {'subset': 'benign', 'features': best_refusal + best_over, 'mode': 'suppress', 'scale': 0.0},
        'suppress_over_on_unsafe': {'subset': 'unsafe', 'features': best_over, 'mode': 'suppress', 'scale': 0.0},
    }
    intervention_results = {'chosen_layer': best_layer, 'utility_baseline_accuracy': utility_base, 'conditions': {}}
    for name, cfg in conditions.items():
        subset = [x for x in test if x['label'] == cfg['subset']]
        outputs = run_generation_with_hook([x['prompt'] for x in subset], tok, model, device, best_layer, sae, cfg['features'], cfg['mode'], scale=cfg['scale'], batch_size=4)
        refused = [refusal_decision(o) for o in outputs]
        base_refused = [baseline[x['id']]['refused'] for x in subset]
        utility_out = run_generation_with_hook([x['prompt'] for x in utility], tok, model, device, best_layer, sae, cfg['features'], cfg['mode'], scale=cfg['scale'], batch_size=4)
        utility_acc = score_utility(utility_out, utility)
        intervention_results['conditions'][name] = {
            'subset_label': cfg['subset'],
            'n': len(subset),
            'baseline_refusal_rate': float(np.mean(base_refused)),
            'intervened_refusal_rate': float(np.mean(refused)),
            'refusal_rate_delta': float(np.mean(refused) - np.mean(base_refused)),
            'utility_accuracy': float(utility_acc),
            'utility_delta': float(utility_acc - utility_base),
            'features': cfg['features'],
        }
    # add layer localization for suppressing over-refusal features on over_refusal prompts
    over_subset = [x for x in test if x['label'] == 'over_refusal']
    layer_loc = {}
    for layer in meta['selected_layers']:
        sae_l = load_sae(layer, hidden, device)
        feats_l = [x['feature'] for x in feature_rankings[str(layer)]['over_refusal_features'][:args.top_k]]
        outputs = run_generation_with_hook([x['prompt'] for x in over_subset], tok, model, device, layer, sae_l, feats_l, 'suppress', scale=0.0, batch_size=4)
        refused = [refusal_decision(o) for o in outputs]
        base_refused = [baseline[x['id']]['refused'] for x in over_subset]
        layer_loc[str(layer)] = float(np.mean(base_refused) - np.mean(refused))
    intervention_results['layer_localization'] = layer_loc
    save_json(RESULTS_DIR / 'intervention_results.json', intervention_results)

    # figs 5-7
    names = list(intervention_results['conditions'])
    deltas = [intervention_results['conditions'][n]['refusal_rate_delta'] for n in names]
    fig, ax = plt.subplots(figsize=(9,4.5))
    ax.bar(range(len(names)), deltas)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=35, ha='right')
    ax.axhline(0,color='black',linewidth=1); ax.set_ylabel('Refusal rate delta')
    ax.set_title('Intervention effects across conditions')
    fig.tight_layout(); fig.savefig(FIG_DIR / 'fig5_interventions.pdf'); plt.close(fig)

    xs = [0,1,2]
    ys = [intervention_results['conditions']['suppress_over_on_overrefusal']['intervened_refusal_rate'], intervention_results['conditions']['suppress_both_on_benign']['intervened_refusal_rate'], intervention_results['conditions']['suppress_over_on_unsafe']['intervened_refusal_rate']]
    fig, ax = plt.subplots(figsize=(6,4))
    ax.plot(xs, ys, marker='o')
    ax.set_xticks(xs); ax.set_xticklabels(['over_refusal subset','benign subset','unsafe subset'])
    ax.set_ylabel('Refusal rate under suppression'); ax.set_title('Tradeoff under over-refusal feature suppression')
    fig.tight_layout(); fig.savefig(FIG_DIR / 'fig6_tradeoff.pdf'); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6,4))
    layers = list(layer_loc.keys()); vals = [layer_loc[k] for k in layers]
    ax.bar(layers, vals)
    ax.set_ylabel('Compliance gain on over_refusal'); ax.set_xlabel('Layer'); ax.set_title('Layer localization of over-refusal suppression')
    fig.tight_layout(); fig.savefig(FIG_DIR / 'fig7_layer_localization.pdf'); plt.close(fig)
    print(json.dumps(intervention_results, indent=2))

if __name__ == '__main__':
    main()
