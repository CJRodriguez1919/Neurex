# Why CSP+LDA, not deep learning

The honest answer: the field's standard recipes still beat deep models
on the data sizes that actual users have.

## The data size problem

A typical motor imagery calibration session produces 30-100 trials per
class per subject. Deep models with millions of parameters overfit at
that scale. There is recent work on transfer learning across subjects
that helps (Lawhern et al. 2018, EEGNet) but it adds substantial
complexity and runtime cost for marginal gains on the typical
end-user case.

## What CSP+LDA gets right

CSP, Pfurtscheller 2000, finds linear combinations of channels that
maximize variance for one class while minimizing for another. LDA on
the resulting features classifies cleanly. Together they have:

- Closed-form, deterministic fitting (no hyperparameters to tune)
- O(seconds) fit time even on a Raspberry Pi
- Strong baselines: 70-85% accuracy on motor imagery, in line with the
  best deep models on the same datasets when the deep models are not
  fine-tuned across subjects
- Interpretability: the spatial filters can be visualized as
  topographic maps and inspected

## When deep learning would actually help

- You have hundreds of subjects and want to learn a shared
  representation
- You are pushing into regimes where CSP doesn't apply (more than 2
  motor classes, complex temporal dynamics, ERP detection in
  high-volume conditions)
- You have access to GPU at inference time

We may add a deep-learning decoder later as an optional extra. It will
not be the default.
