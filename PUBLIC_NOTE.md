# When sparse feature interventions fail for the right reason

Most interpretability writeups try to end with a clean control knob.
This one doesn’t.

I set out to separate two behaviors in a small instruction-tuned model:
- correct refusal on genuinely unsafe prompts
- over-refusal on benign prompts that merely look dangerous

The initial result was a null: sparse autoencoder feature families did not cleanly disentangle the two.

The obvious objections were also obvious confounds:
1. maybe the SAE was not actually sparse enough
2. maybe the evaluation was underpowered
3. maybe there was no causal refusal mechanism to find in the first place

So I reran the project harder.

## What changed in the follow-up

I replaced the original dense-ish SAE setup with TopK SAEs, which force exact sparsity. I also increased evaluation power and added a positive-control residual-stream steering experiment.

That matters because a null result is only interesting if the boring explanations stop working.

## The result in one sentence

The null survived, but for a much sharper reason: the model appears to store unsafe refusal and over-refusal on a shared residual direction, while the SAE feature-ranking method fails to recover that direction as a usable causal handle.

## The evidence

On the 0.5B model:
- the residual directions for unsafe refusal and over-refusal are highly aligned at the main intervention layer
- cosine similarity at layer 18 is about 0.79
- steering that direction changes refusal behavior strongly
- suppressing the supposed "over-refusal" direction also suppresses unsafe refusal

That means the mechanism is real and causal. It just is not cleanly disentangled.

On the SAE side:
- TopK SAEs remove the “not sparse enough” excuse
- larger runs remove the “too little data” excuse
- even suppressing 1000 of 7168 TopK features barely moves unsafe refusal

So the failure is not that there are too few features. It is that class-mean feature ranking is a bad proxy for the causal axis.

## The 1.5B replication made the story better, not cleaner

At 1.5B, the same entanglement weakens in later layers instead of disappearing entirely. The cosine between unsafe-refusal and over-refusal directions drops substantially, but the positive-control steering still works.

That suggests a more interesting scaling story than “small models are messy, large models solve it.”
The geometry changes with scale, but not in a way that makes naive feature-family control suddenly valid.

## Why I think this result is useful

A lot of mechanistic-interpretability work dies in one of two ways:
- pretty stories with no causal test
- negative results that are too weak to rule anything out

This project landed in a more useful middle.
The causal axis exists.
The intervention method failed.
And the failure is diagnosable.

That is a better research outcome than forcing a fake success.

## Repo and paper

The full repo, figures, follow-up findings, and paper draft are here:
https://github.com/rathodkunj2005/refusal-feature-interp

If you want the short version, read:
- `FINDINGS.md`
- `paper/paper.pdf`

## Closing thought

The lesson is not “SAEs are useless.”
The lesson is that feature discovery and feature selection are different problems.
A sparse dictionary can be good while the ranking heuristic is junk.
That distinction is where the next real progress probably lives.
