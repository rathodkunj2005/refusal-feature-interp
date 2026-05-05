1/ New result from my refusal-interpretability project:
I tried to separate correct refusal on unsafe prompts from over-refusal on benign prompts.

The updated result is not a clean disentanglement win.
It’s more interesting than that.

2/ The original null could have had boring explanations:
- SAE not sparse enough
- eval underpowered
- no real causal refusal mechanism

So I reran it harder with TopK SAEs, bigger evals, and a positive-control steering experiment.

3/ The null survived.
But now the reason is sharper:
unsafe refusal and over-refusal appear to live on a shared residual direction, while the SAE feature-ranking method fails to recover that direction cleanly.

4/ On the 0.5B model:
- unsafe vs over-refusal residual directions are highly aligned
- cosine at layer 18 is ~0.79
- steering that direction strongly changes behavior
- suppressing the supposed “over-refusal” direction also suppresses unsafe refusal

5/ That means the mechanism is real and causal.
It just isn’t neatly disentangled by the feature-family method.

That’s a much better conclusion than “nothing happened.”

6/ On the SAE side:
- TopK SAEs remove the “not sparse enough” excuse
- larger runs remove the “too little data” excuse
- suppressing even 1000 / 7168 TopK features barely moves unsafe refusal

7/ So the failure is not “we needed more features.”
The failure is that class-mean feature ranking looks like a bad proxy for the actual causal axis.

Sparse dictionary maybe fine.
Feature-selection heuristic maybe junk.

8/ The 1.5B replication made the story better, not cleaner.
The alignment weakens in later layers, but positive-control steering still works.

So scale changes the geometry, but doesn’t magically validate naive feature-family control.

9/ My current takeaway:
feature discovery and feature selection are different problems.
You can have a decent sparse basis and still fail to identify the causal handle that matters.

10/ I’d rather publish that honestly than force a fake disentanglement success.

Repo + paper draft:
https://github.com/rathodkunj2005/refusal-feature-interp

Best entry points:
- FINDINGS.md
- paper/paper.pdf