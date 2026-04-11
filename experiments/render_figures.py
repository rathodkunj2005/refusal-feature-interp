import os
from pathlib import Path
figs=["fig1_baseline.pdf","fig2_feature_heatmap.pdf","fig3_feature_scatter.pdf","fig4_feature_distributions.pdf","fig5_interventions.pdf","fig6_tradeoff.pdf","fig7_layer_localization.pdf","fig8_paraphrase_robustness.pdf","fig9_specificity.pdf"]
base=Path(__file__).resolve().parents[1]/"figures"
missing=[f for f in figs if not (base/f).exists()]
if missing: raise SystemExit(f"Missing figures: {missing}")
print("All figures present")
