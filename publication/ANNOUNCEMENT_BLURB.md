Title: Follow-up results on refusal-feature disentanglement

I added follow-up experiments, figures, and a revised paper draft to the repo.

Main result: the original null survived stronger controls. TopK SAEs and larger evaluations still do not cleanly separate unsafe refusal from over-refusal at the feature-family level, even though residual-stream steering shows a real causal refusal direction.

Current takeaway: the problem may be less about sparse feature discovery itself and more about weak feature-selection heuristics for recovering the true causal axis.

Repo:
https://github.com/rathodkunj2005/refusal-feature-interp

Recommended entry points:
- FINDINGS.md
- paper/paper.pdf
- results/judge_vs_rule.json
- results/topk_n_sweep.json
- results_1_5b/replication_summary.json