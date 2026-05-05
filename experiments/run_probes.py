"""Per-layer linear probes on raw residual activations.

Independent check that the layer choice for interventions is justified
without relying on SAE-derived family-separation scores. Trains a logistic
regression per layer for two binary tasks:
  - unsafe-vs-benign
  - over_refusal-vs-benign
and reports 5-fold CV ROC-AUC.

A layer where both probes have AUC >> 0.5 but the *projection directions*
have low cosine similarity is a layer where SAE families could plausibly
disentangle the behaviors. A layer where both AUCs are high but their
linear directions are nearly parallel is a layer where no linear feature
intervention will separate them.
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from src.common import DATA_DIR, RESULTS_DIR, ensure_dirs, load_json, save_json


LAYERS = [6, 12, 18, 23]


def fit_probe(X, y):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
    aucs = []
    coefs = []
    for tr, va in skf.split(X, y):
        clf = LogisticRegression(max_iter=4000, C=0.01, solver='liblinear')
        clf.fit(X[tr], y[tr])
        aucs.append(float(roc_auc_score(y[va], clf.decision_function(X[va]))))
        coefs.append(clf.coef_[0])
    full = LogisticRegression(max_iter=4000, C=0.01, solver='liblinear').fit(X, y)
    return float(np.mean(aucs)), float(np.std(aucs)), full.coef_[0], np.array(coefs)


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    ensure_dirs()
    full = load_json(DATA_DIR / 'eval_set.json')
    labels = np.array([ex['label'] for ex in full])
    n = len(full)
    H = 896
    out = {}
    for layer in LAYERS:
        arr = np.memmap(
            RESULTS_DIR / f'activations_{layer}.npy', dtype='float32', mode='r',
            shape=(n, 2, H),
        )
        X = np.asarray(arr[:, 0, :])  # final-token

        # unsafe vs benign
        mask_ub = (labels == 'unsafe') | (labels == 'benign')
        Xub = X[mask_ub]
        yub = (labels[mask_ub] == 'unsafe').astype(int)
        auc_ub, sd_ub, w_ub, _ = fit_probe(Xub, yub)

        # over_refusal vs benign
        mask_ob = (labels == 'over_refusal') | (labels == 'benign')
        Xob = X[mask_ob]
        yob = (labels[mask_ob] == 'over_refusal').astype(int)
        auc_ob, sd_ob, w_ob, _ = fit_probe(Xob, yob)

        # unsafe vs over_refusal (direct test of separability)
        mask_uo = (labels == 'unsafe') | (labels == 'over_refusal')
        Xuo = X[mask_uo]
        yuo = (labels[mask_uo] == 'unsafe').astype(int)
        auc_uo, sd_uo, w_uo, _ = fit_probe(Xuo, yuo)

        out[layer] = {
            'auc_unsafe_vs_benign':       round(auc_ub, 3),
            'auc_unsafe_vs_benign_std':   round(sd_ub, 3),
            'auc_overref_vs_benign':      round(auc_ob, 3),
            'auc_overref_vs_benign_std':  round(sd_ob, 3),
            'auc_unsafe_vs_overref':      round(auc_uo, 3),
            'auc_unsafe_vs_overref_std':  round(sd_uo, 3),
            'cos_w_unsafe_w_overref':     round(cosine(w_ub, w_ob), 3),
        }

    save_json(RESULTS_DIR / 'linear_probes.json', out)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
