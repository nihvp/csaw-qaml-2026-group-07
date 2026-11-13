# Team submission write-up

- Team ID, region (`mena` or `us-canada`), submission ID: mena-group-07, mena, submission-009
- Model family (QNN / QCNN), scenario, access and objective: QCNN, attack, black-box, targeted
- Contributors: Group 7 - Mohammed Bin Ali Maqqavi, Mohammed Abdul Haris, Muhammed Nihal, Manil Laroussi

## Method

Surrogate-fitting attack. The hidden black-box QCNN of each run has the public architecture (fixed PCA -> 8 RY angles -> SU(4)
convolution/pooling circuit 8->4->2->1 -> X/Y/Z readout -> linear head), so its behaviour is a function of only 8 angles. For each run (0-4) we:

1. **Explore:** send images perturbed by random mixtures of the 8 fixed PCA directions (each always within 8/255 of the supplied
   original, as the service requires) and record the returned probabilities (about 20 queries per image).
2. **Fit a surrogate:** start from the closest of the 5 public hardened QCNN checkpoints and train all of its parameters (circuit
   weights and head) with a KL loss so that softmax(surrogate) matches the hidden probabilities.
3. **Attack the surrogate:** white-box PGD (margin loss pushed past the decision boundary, cosine step size, 100 steps, one warm start
   from the best point so far plus 3 random restarts) inside the 8/255 box, kept strictly under the cap (8/255 - 1e-9).
4. **Verify on the service and iterate:** query the candidates, keep a candidate only if the hidden model's margin improves, add every
   answer to the training set, refit, repeat. Nothing is submitted unless the hidden model confirmed it.

The targeted and untargeted routes of a run serve the same hidden model (checked on the QNN family: identical clean answers), so we
pooled the query answers of both routes into one training set; each route kept its own per-image allowance and counter.
Targets are the organizer-supplied ones.
Only the supplied approved black-box images, the public kit models and the issued endpoint were used. No evaluation labels, no training on evaluation records.

## Reproduce

Needs the group's private URL and token (not included) and the live service, so exact numbers depend on the service answers.
Candidate generation uses unseeded random restarts, so a rerun produces different candidates.

```bash
python attack_tools/blackbox_surrogate.py --family qcnn --run K --work <scratch dir> \
    --out-untargeted submissions/submission-008/attack --out-targeted submissions/submission-009/attack \
    --explore 20 --rounds 6        # K = 0..4
```

Source: `attack/source/blackbox_surrogate.py` (attack) and `attack/source/bb_lib.py` (query-safe client: persistent cache so no image is paid
twice, per-image counters with a hard cap below 273, no automatic retries of a request, token never printed or logged).
Hardware: CPU only (Apple M-series laptop), about 15 minutes per run. Python 3.11, versions pinned in `kit/requirements-cpu.lock`.
Runs 2 and 3 were interrupted once by a dropped connection (two short server blips about a minute apart). The client never retries a request itself; after the
service's free health check passed, we restarted the whole job, which reused every cached answer. Run 2 resumed from its saved best result. The interrupted
requests were conservatively counted as charged.

## Query accounting (this route: qcnn/targeted)

| Run | Hidden-model successes | Queries used (all 37 images) | Max queries on one image | Surrogate start | Training points |
|---|---|---|---|---|---|
| 0 | 6/37 | 682 | 22 | hardened run-2 | 1619 |
| 1 | 3/37 | 689 | 23 | hardened run-3 | 1639 |
| 2 | 3/37 | 904 | 31 | hardened run-1 | 2757 |
| 3 | 2/37 | 721 | 23 | hardened run-1 | 2224 |
| 4 | 4/37 | 693 | 22 | hardened run-1 | 1659 |

Per-image limit 273; the highest use on any image was 31. Per-run reports are in `attack/bb_report_run*.json`.

## Results and limitations

Measured against the live hidden models through the service (not organizer-verified): 18/185 = 9.7% of image-run pairs
are classified as the assigned target.
On the clean input the hidden model predicted the assigned target for 0 of the 185 image-run pairs, so no counted success is an image that was already wrong in that way.
Every submitted image was checked: exact ID order, float64, finite, in [0,1], maximum change below 8/255 with zero tolerance.

Limitations: the QCNN surrogate is less accurate than the QNN one (mean L1 probability error about 0.10-0.16 on fresh candidates). After the first round it
predicted almost no further flips, so the remaining images appear not attackable at 8/255 by this method. For the untargeted objective, images the hidden
model already misclassifies cannot be told apart without true labels, so the organizers' count (originally-correct images only, with a 95% lower bound)
will differ from ours. Road Signs is a public/exposed benchmark.

## Security analysis and mitigation

The model sees only 8 numbers (fixed public PCA), so a few hundred queries inside the permitted image ball are enough to fit a surrogate that tracks the hidden
model well enough to transfer attacks. Per-image query limits alone do not prevent this. Mitigations: return only the predicted label (or coarse/noisy
probabilities), detect many near-duplicate queries, use a non-public or randomized preprocessing, and train with stronger adaptive adversarial training.
Claims are limited to this educational benchmark.

## Assistance and sources

Material AI assistance: the attack code, the analysis and this write-up were produced with Claude Code (Anthropic) and reviewed by the team. External software:
PyTorch, PennyLane, NumPy as pinned in the kit. Data: organizer-supplied Road Signs kit (CC0, see `kit/DATA_ATTRIBUTION.md`). No other external code or data.
