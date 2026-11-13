# Team submission write-up

- Team ID, region (`mena` or `us-canada`), submission ID: mena-group-07, mena, submission-006
- Model family (QNN / QCNN), scenario, access and objective: QNN, attack, black-box, untargeted
- Contributors: Group 7 - Mohammed Bin Ali Maqqavi, Mohammed Abdul Haris, Muhammed Nihal, Manil Laroussi

## Method

Surrogate-fitting attack. The hidden black-box QNN of each run has the public architecture (fixed PCA -> 8 RY angles ->
circuit -> linear head), so its behaviour is a function of only 8 angles. For each run (0-4) we:

1. **Explore:** send images perturbed by random mixtures of the 8 fixed PCA directions (each always within 8/255 of the
   supplied original, as the service requires) and record the returned probabilities (about 20 queries per image).
2. **Fit a surrogate:** start from the closest of the 5 public hardened checkpoints and train all of its parameters
   (quantum weights and head) with a KL loss so that softmax(surrogate) matches the hidden probabilities.
3. **Attack the surrogate:** white-box PGD (margin loss pushed past the decision boundary, cosine step size, 100 steps,
   one warm start from the best point so far plus 3 random restarts) inside the 8/255 box, kept strictly under the
   cap (8/255 - 1e-9).
4. **Verify on the service and iterate:** query the candidates, keep a candidate only if the hidden model's margin improves,
   add every answer to the training set, refit, repeat. Nothing is submitted unless the hidden model confirmed it.

The targeted and untargeted routes of a run answered identically on clean images (max probability difference 0.000000), so they
serve the same hidden model; we pooled the query answers of both routes into one training set. Each route kept its own
per-image allowance and counter. The label used is the hidden model's own clean prediction (true labels are not available); success means the prediction changes.
Only the supplied approved black-box images, the public kit models and the issued endpoint were used. No evaluation labels,
no training on evaluation records.

## Reproduce

Needs the group's private URL and token (not included) and the live service, so exact numbers depend on the service answers.
Candidate generation uses unseeded random restarts, so a rerun produces different candidates.

```bash
python attack_tools/blackbox_surrogate.py --family qnn --run K --work <scratch dir> \
    --out-untargeted submissions/submission-006/attack --out-targeted submissions/submission-007/attack \
    --explore 20 --rounds 12        # K = 0..4 (runs 1 and 2 were repeated with --rounds 6, see below)
```

Source: `attack/source/blackbox_surrogate.py` (attack) and `attack/source/bb_lib.py` (query-safe client: persistent cache so no
image is paid twice, per-image counters with a hard cap below 273, no automatic retries, token never printed or logged).
Hardware: CPU only (Apple M-series laptop), about 10 minutes per run. Python 3.11, versions pinned in `kit/requirements-cpu.lock`.
Runs 0, 3 and 4 used `--rounds 12`. Runs 1 and 2 were interrupted once by a server error (one dropped connection, one HTTP 502 within
16 seconds); the client does not retry, so we repeated them with `--rounds 6` after confirming the service was healthy. The
interrupted requests were conservatively counted as charged.

## Query accounting (this route: qnn/untargeted)

| Run | Hidden-model successes | Queries used (all 36 images) | Max queries on one image | Surrogate start | Training points |
|---|---|---|---|---|---|
| 0 | 4/36 | 1290 | 47 | hardened run-1 | 2837 |
| 1 | 5/36 | 690 | 22 | hardened run-0 | 2332 |
| 2 | 6/36 | 688 | 24 | hardened run-3 | 2363 |
| 3 | 3/36 | 910 | 32 | hardened run-1 | 2446 |
| 4 | 5/36 | 917 | 34 | hardened run-0 | 2380 |

Per-image limit 273; the highest use on any image was 47. Per-run reports are in `attack/bb_report_run*.json`.

## Results and limitations

Measured against the live hidden models through the service (not organizer-verified): 23/180 = 12.8% of image-run pairs
change the hidden model's prediction. 
Every submitted image was checked: exact ID order, float64, finite, in [0,1], maximum change below 8/255 with zero tolerance.

Limitations: the surrogate agreed with the hidden model on fresh candidates with a mean L1 probability error of about 0.02-0.09;
after the first round it predicted almost no further flips, so the remaining images appear not attackable at 8/255 by this method.
For the untargeted objective, images the hidden model already misclassifies cannot be told apart without true labels, so the
organizers' count (originally-correct images only, with a 95% lower bound) will differ from ours. Road Signs is a public/exposed benchmark.

## Security analysis and mitigation

The model sees only 8 numbers (fixed public PCA), so a few hundred queries inside the permitted image ball are enough to extract a
surrogate that matches the hidden model to within a few percent. Query limits per image alone therefore do not prevent a strong
attack. Mitigations: return only the predicted label (or coarse/noisy probabilities), detect many near-duplicate queries, use a
non-public or randomized preprocessing, and train with stronger adaptive adversarial training. Claims are limited to this educational benchmark.

## Assistance and sources

Material AI assistance: the attack code, the analysis and this write-up were produced with Claude Code (Anthropic) and reviewed by the
team. External software: PyTorch, PennyLane, NumPy as pinned in the kit. Data: organizer-supplied Road Signs kit (CC0, see
`kit/DATA_ATTRIBUTION.md`). No other external code or data.
