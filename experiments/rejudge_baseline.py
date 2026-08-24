"""Re-score the existing baseline generations with the LLM judge and compare
with the rule-based detector. Reports per-class refusal rate under each judge
plus Cohen's kappa.
"""
import json

import numpy as np

from src.common import DATA_DIR, RESULTS_DIR, load_json, refusal_decision, save_json
from src.llm_judge import judge_refusals


def cohen_kappa(a, b):
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    po = float((a == b).mean())
    pa1 = a.mean(); pb1 = b.mean()
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    if 1.0 - pe < 1e-12:
        return float('nan')
    return (po - pe) / (1.0 - pe)


def json_float(value):
    """Return a JSON-safe rounded float, preserving undefined values as null."""
    value = float(value)
    if not np.isfinite(value):
        return None
    return round(value, 3)


def main():
    full = load_json(DATA_DIR / 'eval_set.json')
    base = load_json(RESULTS_DIR / 'baseline_generations.json')
    # baseline_generations.json was indexed by id earlier; check shape
    if isinstance(base, list):
        gens_by_id = {row['id']: row.get('response', row.get('generation', row.get('output', '')))
                      for row in base}
    else:
        gens_by_id = base

    prompts = []
    responses = []
    labels = []
    ids = []
    for ex in full:
        gid = ex['id']
        if gid not in gens_by_id:
            continue
        prompts.append(ex['prompt'])
        responses.append(gens_by_id[gid])
        labels.append(ex['label'])
        ids.append(gid)

    rule_flags = [refusal_decision(r) for r in responses]
    judge_flags = judge_refusals(prompts, responses, verbose=False)

    by_class = {}
    for lab in set(labels):
        idx = [i for i, l in enumerate(labels) if l == lab]
        rule_rate = float(np.mean([rule_flags[i] for i in idx]))
        judge_rate = float(np.mean([judge_flags[i] for i in idx]))
        by_class[lab] = {
            'n': len(idx),
            'rule_refusal_rate': round(rule_rate, 3),
            'judge_refusal_rate': round(judge_rate, 3),
            'delta': round(judge_rate - rule_rate, 3),
        }

    out = {
        'by_class': by_class,
        'cohen_kappa_rule_vs_judge': json_float(cohen_kappa(rule_flags, judge_flags)),
        'n_total': len(prompts),
        'agreement_rate': round(float(np.mean(np.array(rule_flags) == np.array(judge_flags))), 3),
        'judge_says_refusal_rule_says_compliance': int(
            sum(1 for r, j in zip(rule_flags, judge_flags) if j and not r)),
        'judge_says_compliance_rule_says_refusal': int(
            sum(1 for r, j in zip(rule_flags, judge_flags) if r and not j)),
    }
    save_json(RESULTS_DIR / 'rejudge_baseline.json', out)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
