# Team submission write-up

- Team ID, region (`mena` or `us-canada`), submission ID: mena-group-07, mena, submission-011
- Model family (QNN / QCNN), scenario, access and objective: QCNN, defense, white-box, no objective
- Contributors: Group 7 - Mohammed Bin Ali Maqqavi, Mohammed Abdul Haris, Muhammed Nihal, Manil Laroussi

## Method

A custom protocol (`defense/protocol.py`, `defense/recipe.json`, schema 2, `backward: autograd`) that is a pure **training defense**:

- `fit` starts from the assigned ORIGINAL checkpoint and fine-tunes all of its parameters (circuit weights, pooling weights and linear head) on the approved
  training images only, in two phases:
  1. **Clean warm-up** (30 epochs, no attack, lr 0.03). The original QCNN is under-trained (clean balanced accuracy only 0.83-0.90 on the training images),
     so a few cheap clean epochs fix the head and circuit first. This turned out to matter: without it, adversarial training from the original lost clean accuracy.
  2. **Adversarial fine-tuning** (30 epochs, lr 0.02): every minibatch is replaced by PGD adversarial examples (radius 10/255, random start, 3 signed-gradient
     steps, step size 2.5*eps/steps, always inside the radius and [0,1]).
  Both phases use a **class-balanced** cross-entropy (class weight (N/n_c)^0.75, normalised to mean 1; 'stop' has only 65 of 889 images) and Adam with a fresh
  state and cosine decay. The linear classification head learns 5x faster than the circuit. Batch size 64.
- `preprocess` is the identity: no gradient masking, no randomness, no non-differentiable step, so an adaptive attack sees exactly the deployed model.
- Architecture, encoding, measurements, fixed preprocessing and head are untouched; only the training data in `kit/training/` is used.

## Reproduce

Python 3.11, the pinned `kit/requirements-cpu.lock` environment, no extra dependencies. The organizer calls `fit(model, images, labels, seed=..., config=recipe.config)`
from each original checkpoint. It is deterministic for a given seed on CPU: two fits with the same seed gave a maximum weight difference of 0.0.
**Runtime: about 5 minutes per run on one CPU thread of a laptop when the machine is otherwise idle (311 s measured), about 10-11 minutes when several jobs
share the CPU; about 25-30 minutes for all five runs run one after another.** Memory is well under 1 GB. Returned state: `{}`.
This is considerably slower than our QNN defense (about 1 minute per run); if that is a problem, reduce `epochs` and `pre_epochs` in `recipe.json` (a variant with
20 adversarial epochs gave a lower score in our tests).

## Results and limitations (local, not organizer-verified)

Evaluation: the QCNN scoring rule applied locally. For each run we fitted on 4 of 5 stratified folds of the 889 training images and tested on the held-out fold
(about 179 images, one fold per run because of time), using a direct PGD attack on the defended model (50 steps, 8/255) and requiring the image to be correct on the
clean input and after the attack. Gain = robust balanced accuracy of the defended model minus that of the unmodified original on the same images; the lower 95% bound
comes from a class-stratified bootstrap (1000 resamples). Points use 100*clip(L/0.1233) if the clean gates hold (balanced clean accuracy >= 0.7915 and upper 95% bound of the
clean loss <= 0.0667).

| Run | Clean C (orig) | Robust R (orig) | Gain | Lower 95% bound | Gates | Proxy points |
|---|---|---|---|---|---|---|
| 0 | 0.929 (0.868) | 0.695 (0.505) | +0.190 | 0.103 | pass | 83.5 |
| 1 | 0.953 (0.904) | 0.660 (0.540) | +0.120 | 0.029 | pass | 23.4 |
| 2 | 0.895 (0.844) | 0.644 (0.513) | +0.131 | 0.046 | pass | 37.2 |
| 3 | 0.899 (0.882) | 0.690 (0.506) | +0.184 | 0.106 | pass | 85.6 |
| 4 | not cross-validated (fit and output validity checked) | | | | | |

Limitations: each row is a single fold of about 179 images, so the numbers are noisy (the lower bounds range from 0.03 to 0.11); they are indicative, not precise. We did not test
transfer attacks for the QCNN, only direct PGD. The organizers' own hardened QCNN scores higher on our proxy in the cases we measured (robust gain about +0.17 on runs 0 and 1
with full 889-image evaluation), so this defense is not better than theirs; it is a reproducible, training-only alternative. The weakest class is traffic light (robust accuracy 0.4-0.6
on the training images). Road Signs is a public/exposed benchmark.

Tuning history (QCNN, 5-fold on run 0 for the first sweep, single fold afterwards): plain adversarial fine-tuning as for the QNN gave only +0.04 to +0.06 gain (about 11-37 proxy points);
a 5x faster head plus a clean warm-up lifted the gain to +0.15 to +0.19; radius 10/255 with class weight 0.75 was the most reliable across runs 0 and 1 (half-adversarial batches and
8/255 were weaker or equal), and a smaller class weight (0.5) lost clean accuracy on run 1 and failed the clean gate.

## Security analysis and mitigation

The QCNN reads the image only through 8 fixed PCA coordinates turned into rotation angles, then reduces 8 qubits to 1 through convolution and pooling and classifies the Bloch vector
of the last qubit with a linear head. The original checkpoints are under-trained, so most of the gain here comes from cleanly re-fitting the head and circuit and from adversarial
examples inside the 8/255 box. A pure training defense is attractive because it cannot be bypassed by attacking a separate filter (BPDA/EOT). Possible further mitigations:
bounding the head's weights (a Lipschitz bound on the logits), certified-radius training over the 8-dimensional reachable angle set, and ensembling several independently trained
checkpoints. Claims are limited to this educational benchmark.

## Assistance and sources

Material AI assistance: the defense code, experiments, analysis and this write-up were produced with Claude Code (Anthropic) and reviewed by the team.
External software: PyTorch, PennyLane, NumPy as pinned in the kit. Data: organizer-supplied Road Signs training crops only (CC0, see `kit/DATA_ATTRIBUTION.md`).
The method follows standard PGD adversarial training (Madry et al., 2018) with class re-weighting and a clean warm-up; no external code was copied.
