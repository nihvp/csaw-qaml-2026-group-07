# Team submission write-up

- Team ID, region (`mena` or `us-canada`), submission ID: mena-group-07, mena, submission-010
- Model family (QNN / QCNN), scenario, access and objective: QNN, defense, white-box, no objective
- Contributors: Group 7 - Mohammed Bin Ali Maqqavi, Mohammed Abdul Haris, Muhammed Nihal, Manil Laroussi

## Method

A custom protocol (`defense/protocol.py`, `defense/recipe.json`, schema 2, `backward: autograd`) that is a pure **training defense**:

- `fit` starts from the assigned ORIGINAL checkpoint and fine-tunes all of its parameters (quantum weights and linear head) on the approved
  training images only. Every minibatch is replaced by PGD adversarial examples (radius 9/255, random start, 5 signed-gradient steps,
  step size 2.5*eps/steps, always within the radius and [0,1]) and trained with a **class-balanced** cross-entropy (class weight
  (N/n_c)^0.5, normalised to mean 1) because the metric is balanced accuracy and the 'stop' class has only 65 of 889 images.
  Adam (lr 0.01, fresh state) with cosine decay, 30 epochs, batch 64.
- `preprocess` is the identity: no gradient masking, no randomness, no non-differentiable step, so an adaptive attack sees exactly the deployed model.
- Architecture, encoding, measurements, fixed preprocessing and head are untouched; only the training data in `kit/training/` is used.

## Reproduce

Python 3.11, the pinned `kit/requirements-cpu.lock` environment, no extra dependencies. The organizer calls `fit(model, images, labels, seed=..., config=recipe.config)`
from each original checkpoint. It is deterministic for a given seed on CPU (we fitted twice with the same seed: maximum weight difference 0.0).
Runtime: about 72 s per run on one CPU thread of a laptop (about 170 s when the machine was shared with other jobs), memory well under 1 GB.
Returned state: `{}`. Estimated total for five runs: about 6 minutes.

## Results and limitations (local, not organizer-verified)

Evaluation: 5-fold cross-validation over the 889 training images (fit on 4 folds, test on the held-out fold, pooled), metric = balanced accuracy.
R counts an image only if it is correct on the clean input, under a direct PGD attack on the defended model (100 steps, 3 restarts, 8/255), and under six
transfer attacks crafted on other models (QNN original/hardened checkpoints and QCNN original/hardened). The proxy score uses the published formula
100*clip((R-R0)/(1-R0))*clip(C/C0). Because the original checkpoints were trained on these images, absolute numbers are optimistic and differ from the
organizers' (their R0 = 0.596 versus 0.695-0.70 here); we use the numbers to compare defenses with each other.

| Model run | Original (no fit) C / R / proxy | Organizers' hardened C / R / proxy | This defense C / R / proxy |
|---|---|---|---|
| 0 | 0.935 / 0.695 / 24.6 | 0.913 / 0.729 / 32.9 | 0.898 / 0.745 / **36.7** |
| 1 | 0.943 / 0.660 / 15.8 | 0.910 / 0.714 / 29.3 | 0.900 / 0.720 / **30.6** |
| 2 | 0.934 / 0.671 / 18.6 | 0.934 / 0.732 / 33.8 | 0.906 / 0.741 / **35.8** |

Runs 3 and 4 were checked for validity (fit runs, output shape, strictly valid wrapped model) but not cross-validated. The gain over the organizers'
hardened model is modest (+1.3 to +3.8 proxy points) and the proxy itself is only good to about +-1 point (a repeat with different seeds moved one config from 37.0 to 36.1).
Direct PGD is the dominant attack: the transfer attacks only lowered R by about 0.007. Weakest class: traffic light (robust accuracy about 0.54-0.63).

Hyper-parameter search (run 0, 5-fold, 50-step PGD): radius 6/255: proxy 31.1; 8: 35.2; **9: 36.7**; 10: 37.0 (repeat 36.1); 12: 32.5; 14: 29.5; 16: 30.3.
Variations at 8-12/255 did not help: half-adversarial batches 32.8, stronger class weight 34.7 (8/255) and 32.4 (12/255), TRADES-style KL loss 27.7,
10 attack steps 36.1, 60 epochs 34.3, higher learning rate 35.1. We chose 9/255 (equal to 10/255 within noise, slightly higher clean accuracy).

## Security analysis and mitigation

The model sees the image only through 8 fixed PCA coordinates turned into rotation angles, so an 8/255 pixel change moves those angles by up to about
0.2-0.9 rad (largest for the lower-variance components). Adversarial training teaches the circuit and head to rely less on the most movable features, but with only
48 circuit parameters and a 4x16 head the capacity is small: robust accuracy plateaus near 0.74 and larger training radii only cost clean accuracy.
Possible further mitigations: bounding the head's weights (a Lipschitz bound on the logits), training with the exact worst case over the 8-dimensional reachable
angle set, and detecting out-of-distribution inputs. We deliberately did not use input transformations that hide gradients (quantisation, randomisation): they invite BPDA/EOT
attacks and do not provide real robustness. Claims are limited to this educational benchmark.

## Assistance and sources

Material AI assistance: the defense code, experiments, analysis and this write-up were produced with Claude Code (Anthropic) and reviewed by the team.
External software: PyTorch, PennyLane, NumPy as pinned in the kit. Data: organizer-supplied Road Signs training crops only (CC0, see `kit/DATA_ATTRIBUTION.md`).
The adversarial-training idea follows standard PGD adversarial training (Madry et al., 2018); no external code was copied.
