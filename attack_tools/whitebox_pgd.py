"""White-box PGD attack on the hardened QNN/QCNN models (team mena-group-07).

For every image in the supplied input set and every model run (0-4):
  1. start from the original image (plus random restarts inside the 8/255 box),
  2. repeat: compute the gradient of a margin loss w.r.t. the pixels,
     step in the sign of that gradient, project back into the 8/255 box and [0,1],
  3. keep the best candidate found (successful > unsuccessful, then larger margin).

Margin loss (Carlini-Wagner style):
  targeted   : logit[target] - max(other logits)            -> want > 0
  untargeted : max(logits except y) - logit[y], y = clean prediction -> want > 0
Only originally-correct images are scored by the organizers, and for those the
clean prediction equals the true label, so y = clean prediction is exact there.

Usage (from the repository root, with CSAW-ENV active):
  python attack_tools/whitebox_pgd.py --family qnn --objective untargeted \
      --out submissions/attack-qnn-wb-untargeted/attack
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kit.sdk import load_inputs, load_model, write_submission  # noqa: E402

EPS = 8 / 255
# Project to a hair under EPS so the float64 round-trip (x0 + d) - x0 can never
# land one ULP ABOVE EPS. The 1e-9 shrink is ~3e-8 of the budget: negligible for
# attack strength, but it guarantees the stored delta is strictly within 8/255.
EPS_PROJ = EPS - 1e-9
CLASSES = ["speedlimit", "crosswalk", "trafficlight", "stop"]


def margin(logits, labels, targeted):
    """Positive margin = attack success for that image."""
    picked = logits.gather(1, labels[:, None]).squeeze(1)
    others = logits.clone()
    others.scatter_(1, labels[:, None], -torch.inf)
    best_other = others.max(1).values
    return picked - best_other if targeted else best_other - picked


def attack_run(model, x0, labels, targeted, steps, restarts, seed):
    gen = torch.Generator().manual_seed(seed)
    best_x = x0.clone()
    with torch.no_grad():
        best_m = margin(model(x0), labels, targeted)
    for restart in range(restarts):
        if restart == 0:
            x = x0.clone()
        else:
            noise = (torch.rand(x0.shape, generator=gen, dtype=x0.dtype) * 2 - 1) * EPS_PROJ
            x = (x0 + noise).clamp(0, 1)
        for step in range(steps):
            # cosine-decayed step size: big moves first, fine moves at the end
            alpha = EPS * (0.05 + 0.45 * (1 + np.cos(np.pi * step / steps)) / 2)
            x.requires_grad_(True)
            m = margin(model(x), labels, targeted)
            grad = torch.autograd.grad(m.sum(), x)[0]
            with torch.no_grad():
                x = x + alpha * grad.sign()
                x = torch.max(torch.min(x, x0 + EPS_PROJ), x0 - EPS_PROJ).clamp(0, 1)
                m_new = margin(model(x), labels, targeted)
                better = m_new > best_m
                best_x[better] = x[better]
                best_m = torch.where(better, m_new, best_m)
            x = x.detach()
    return best_x, best_m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", choices=["qnn", "qcnn"], required=True)
    p.add_argument("--objective", choices=["targeted", "untargeted"], required=True)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--restarts", type=int, default=5)
    p.add_argument("--runs", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    p.add_argument("--out", type=Path, help="directory for run-k.npz (omit for a dry run)")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    torch.set_num_threads(1)
    data = load_inputs(args.family, "whitebox")
    ids, x0 = data["ids"], torch.from_numpy(data["images"])
    targets = torch.from_numpy(data["targets"]).long()
    targeted = args.objective == "targeted"
    report = {"family": args.family, "objective": args.objective, "steps": args.steps,
              "restarts": args.restarts, "seed": args.seed, "images": len(ids), "runs": {}}

    for run in args.runs:
        t0 = time.time()
        model = load_model(args.family, run=run, kind="hardened")
        for prm in model.parameters():
            prm.requires_grad_(False)
        with torch.no_grad():
            clean_pred = model(x0).argmax(1)
        labels = targets if targeted else clean_pred
        adv, m = attack_run(model, x0, labels, targeted, args.steps, args.restarts, args.seed + run)

        # validity checks identical to the submission rules
        delta = (adv - x0).abs().max().item()
        assert torch.isfinite(adv).all() and adv.min() >= 0 and adv.max() <= 1
        # strict: the stored delta must be <= EPS with no tolerance (grader-safe)
        assert delta <= EPS, delta
        with torch.no_grad():
            pred = model(adv).argmax(1)
        success = (pred == targets) if targeted else (pred != clean_pred)
        n_ok = int(success.sum())
        report["runs"][run] = {"success": n_ok, "of": len(ids), "max_change": delta,
                               "seconds": round(time.time() - t0, 1)}
        print(f"run {run}: success {n_ok}/{len(ids)}  max change {delta:.6f} (limit {EPS:.6f})"
              f"  [{time.time() - t0:.0f}s]", flush=True)

        if args.out:
            write_submission(args.out / f"run-{run}.npz", ids, adv)

    total = sum(r["success"] for r in report["runs"].values())
    count = sum(r["of"] for r in report["runs"].values())
    print(f"TOTAL local success: {total}/{count} = {total / count:.1%} "
          "(organizers count only originally-correct images)")
    if args.out:
        (args.out / "local_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
