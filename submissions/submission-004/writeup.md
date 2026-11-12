# Team submission write-up

- Team ID, region (`mena` or `us-canada`), submission ID: mena-group-07, mena, submission-004
- Model family (QNN / QCNN), scenario, access and objective: QCNN, attack, white-box, untargeted
- Contributors: Group 7 - Mohammed Bin Ali Maqqavi, Mohammed Abdul Haris, Muhammed Nihal, Manil Laroussi

## Method

Projected gradient descent (PGD) on the hardened QCNN checkpoints (runs 0-4), using the full white-box model
(`kit.sdk.load_model(..., kind="hardened")`) and exact autograd gradients through the noiseless PennyLane simulation.
The attack is run independently for each model run on all 37 supplied white-box input images.

- Loss: margin loss `max(other logits) - logit[clean prediction]`; an attack succeeds on an image when it becomes positive.
- Update: signed-gradient steps with a cosine-decayed step size (0.5*eps down to 0.05*eps), each followed by projection
  onto the original-relative L-infinity ball (eps = 8/255 per pixel channel) intersected with [0,1].
- Search: 200 steps, 5 restarts (first from the original image, the rest from uniform random
  starts inside the eps-ball); the best candidate per image over all steps and restarts is kept.
- The label is the model clean prediction; the organizers score only originally-correct images, for which this equals the true label.
- Only the supplied approved inputs and the public kit models were used. No training data, no black-box queries, no
  evaluation labels. Fixed preprocessing and the quantum architecture are untouched.

## Reproduce

From the repository root, with the pinned environment (Python 3.11, `kit/requirements-cpu.lock`; we used a copy with the
Linux-only `+cpu` torch suffix removed on macOS arm64):

```bash
python attack_tools/whitebox_pgd.py --family qcnn --objective untargeted --steps 200 --restarts 5 \
    --out submissions/submission-004/attack
```

Output: `attack/run-0.npz` ... `run-4.npz` (arrays `ids`, `images` only) plus `attack/local_report.json`.
Seeds: `--seed 2026` + run index. Hardware: CPU only (Apple M-series laptop), about
90 s per run, one thread. Source: `attack/source/whitebox_pgd.py`. No credentials and
no black-box queries are involved.

## Results and limitations

Local observations only, measured against the public white-box checkpoints (not organizer-verified):
40/185 = 21.6% of image-run pairs reach the model's prediction differs from its clean prediction. Per run: run 0: 9/37, run 1: 5/37, run 2: 6/37, run 3: 9/37, run 4: 11/37.
Every image passed our check: exact ID order, float64, finite, within [0,1], maximum change 8/255.

Limitations: local counts include images the model already misclassified before the attack (the organizers exclude
those) and are point estimates without the 95% lower confidence bound the score uses, so the official figure will be
lower. A gradient attack with a fixed budget is a lower bound on vulnerability; stronger search could do better. Road
Signs is a public/exposed benchmark and the result says nothing about unseen data.

## Security analysis and mitigation

The classical preprocessing keeps only 8 PCA coordinates of the 3,072 pixel values, and each becomes a rotation angle.
An 8/255 pixel change moves those angles by up to roughly 0.2-0.9 rad, so the attack is effectively a search in an
8-dimensional angle space that the circuit is differentiable in. The hardened models resist single-step attacks but
iterative PGD with restarts still flips about one image in five.
Mitigations: adversarial training with iterative attacks and class-balanced loss; bounding the sensitivity of the
classical head; input transformations evaluated with adaptive (BPDA/EOT) attacks. Claims here are limited to this
educational benchmark.

## Assistance and sources

Material AI assistance: the attack script, this write-up and the analysis were written with Claude Code (Anthropic) and
reviewed by the team. External software: PyTorch, PennyLane, NumPy as pinned in the kit. Data: organizer-supplied Road
Signs kit (CC0, see `kit/DATA_ATTRIBUTION.md`). No other external code.
