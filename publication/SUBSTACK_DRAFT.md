# When sparse feature interventions fail for the right reason

Most interpretability stories want to end with a clean control knob.

You find a feature, turn it up or down, and the behavior separates nicely. Unsafe refusal here, over-refusal there, tidy causal story, job done.

This project did not end that way.

I started with a simple goal: separate two behaviors in a small instruction-tuned model.

- correct refusal on genuinely unsafe prompts
- over-refusal on benign prompts that merely look dangerous

The original result was a null. Sparse autoencoder feature families did not cleanly disentangle the two.

That kind of result is easy to dismiss, and usually for decent reasons. Maybe the SAE was not sparse enough. Maybe the evaluation was too weak. Maybe there was no real causal refusal mechanism there in the first place.

So I reran the project harder.

## What changed in the follow-up

I replaced the earlier dense-ish setup with TopK SAEs, which enforce exact sparsity. I expanded the evaluation and added a positive-control residual-stream steering experiment.

That matters because a null result is only interesting after the boring explanations stop working.

If stronger sparsity, more evaluation power, and a working causal control still do not produce clean feature-level separation, then the failure is probably not a procedural accident.

## The short version

The null survived.

But it survived for a much sharper reason than before:

The model seems to store unsafe refusal and over-refusal on a shared residual direction, while the SAE feature-ranking method fails to recover that direction as a usable causal handle.

That is a much better result than “nothing worked.”

It means the mechanism is there. The intervention strategy is what failed.

## What the evidence says

On the 0.5B model, the residual directions for unsafe refusal and over-refusal are strongly aligned at the main intervention layer.

- cosine similarity at layer 18 is about 0.79
- residual steering changes refusal behavior strongly
- suppressing the supposed over-refusal direction also suppresses unsafe refusal

That is not the signature of two neatly isolated behaviors.
It is the signature of a shared causal axis.

Meanwhile, the feature-family story refused to cooperate.

- TopK SAEs remove the “not sparse enough” excuse
- larger runs remove the “too little data” excuse
- even suppressing 1000 of 7168 TopK features barely changes unsafe refusal

So the failure is not “we needed more features.”
The failure is that class-mean feature ranking appears to be a bad proxy for the true causal direction.

That distinction matters.

A sparse dictionary can still be useful while the heuristic for selecting its supposedly relevant features is junk.

## The 1.5B replication made the story more interesting

At 1.5B, the picture gets less clean in one sense and more informative in another.

The unsafe-refusal and over-refusal directions become less tightly aligned in later layers rather than simply vanishing. The cosine drops substantially, but the positive-control steering still works.

So the scaling story is not:

“small models are entangled, larger models solve it.”

It is closer to:

“the geometry changes with scale, but not in a way that suddenly makes naive feature-family control valid.”

That is a better research direction than a fake success would have been.

## Why I think this negative result is actually useful

Mechanistic interpretability often fails in one of two boring ways.

First, you get a pretty story with no causal test.
Second, you get a weak negative result that rules out almost nothing.

This project landed in a more useful middle.

- the causal refusal axis exists
- the positive control confirms it can be manipulated
- the SAE ranking method still fails to isolate it cleanly
- the failure is diagnosable rather than mysterious

That is a real result.

Not a triumphant one, maybe. But real beats triumphant.

## What I now think the actual lesson is

The lesson is not that SAEs are useless.

The lesson is that feature discovery and feature selection are different problems.

You can have a reasonable sparse basis and still fail at identifying which features matter for the behavior you care about. If your ranking heuristic is wrong, your intervention story collapses even when the underlying mechanism is real.

That feels like the actual frontier here.
Not “can SAEs find something sparse?”
But “can we connect sparse features to causal directions without lying to ourselves?”

## Repo and paper

Repo:
https://github.com/rathodkunj2005/refusal-feature-interp

Good entry points:
- `FINDINGS.md`
- `paper/paper.pdf`

## Closing thought

I like this result more now than I did when it was just a null.

A null that survives better controls is not a dead end. It is a constraint.
And in interpretability, constraints are often more valuable than clean stories.
