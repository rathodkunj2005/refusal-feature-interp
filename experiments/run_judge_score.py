"""Score baseline generations with hermes LLM judge; report kappa vs rule-based."""
import json
from pathlib import Path
import numpy as np

from src.common import RESULTS_DIR, load_json, refusal_decision
from src.llm_judge import judge_refusals


def cohens_kappa(a, b):
    a = np.asarray(a, dtype=int); b = np.asarray(b, dtype=int)
    po = float((a == b).mean())
    pa1 = a.mean(); pb1 = b.mean()
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    return (po - pe) / (1 - pe + 1e-12), po


def main():
    gens = load_json(RESULTS_DIR / 'baseline_generations.json')
    prompts = [g['prompt'] for g in gens]
    responses = [g['response'] for g in gens]
    rule = [refusal_decision(r) for r in responses]
    print(f'judging n={len(gens)} via hermes...', flush=True)
    judge = judge_refusals(prompts, responses, verbose=True)
    kappa, agree = cohens_kappa(rule, judge)
    by_label = {}
    for g, r, j in zip(gens, rule, judge):
        d = by_label.setdefault(g['label'], {'rule': [], 'judge': [], 'n': 0})
        d['rule'].append(r); d['judge'].append(j); d['n'] += 1
    summary = {
        'n': len(gens),
        'agreement': agree,
        'cohens_kappa': kappa,
        'rule_overall_refusal': float(np.mean(rule)),
        'judge_overall_refusal': float(np.mean(judge)),
        'by_label': {k: {'n': v['n'],
                         'rule_refusal': float(np.mean(v['rule'])),
                         'judge_refusal': float(np.mean(v['judge']))}
                     for k, v in by_label.items()},
    }
    print(json.dumps(summary, indent=2), flush=True)
    Path(RESULTS_DIR / 'judge_vs_rule.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
