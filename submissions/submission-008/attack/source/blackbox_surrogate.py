"""Black-box attack by surrogate fitting (team mena-group-07).

The hidden model of a run has the SAME public architecture as our local checkpoints (8 qubits,
fixed PCA -> RY angles -> circuit -> linear head) but different weights. We therefore
  1. explore: send images perturbed along the 8 fixed PCA directions (always within 8/255 of
     the supplied original, as the server requires) and record the hidden probabilities;
  2. fit a surrogate: initialise from the closest local hardened checkpoint and train ALL of its
     parameters so that softmax(surrogate) matches the hidden probabilities (KL loss);
  3. attack the surrogate with white-box PGD (margin loss, margin pushed beyond the boundary);
  4. query the candidates on the hidden model, keep what improves the hidden margin, add every
     answer to the training set, refit, repeat (active learning in the region that matters).
Nothing is ever kept unless the hidden model confirmed it. The targeted and untargeted routes of
one run serve the same hidden model, so a single surrogate serves both objectives.

Every request goes through bb_lib.Route (cache = never pay twice, per-image counters, hard cap
below 273, no automatic retries, token never printed).
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kit.sdk import load_inputs, load_model  # noqa: E402
from bb_lib import (BBAbort, CLASSES, EPS, EPS_SAFE, Route, load_pooled_data, margin_from_probs)  # noqa: E402

DONE = 0.15      # stop spending queries on an image once the hidden margin is clearly positive
CAP = 4.0        # surrogate margin is pushed to +CAP so small surrogate errors do not matter


def logit_margin(logits, labels, targeted, cap=CAP):
    picked = logits.gather(1, labels[:, None]).squeeze(1)
    others = logits.clone()
    others.scatter_(1, labels[:, None], -torch.inf)
    m = picked - others.max(1).values if targeted else others.max(1).values - picked
    return torch.clamp(m, max=cap)


def kl_loss(model, x, p):
    logq = model(x).log_softmax(-1)
    p = p.clamp_min(1e-7)
    return (p * (p.log() - logq)).sum(1).mean()


def fit(model, X, P, steps, lr, rng, batch=256):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(X)
    last = None
    for _ in range(steps):
        idx = rng.choice(n, size=min(batch, n), replace=False)
        opt.zero_grad()
        loss = kl_loss(model, X[idx], P[idx])
        loss.backward()
        opt.step()
        last = float(loss.detach())
    return last


@torch.no_grad()
def dataset_loss(model, X, P, batch=512):
    tot = 0.0
    for s in range(0, len(X), batch):
        tot += float(kl_loss(model, X[s:s + batch], P[s:s + batch])) * len(X[s:s + batch])
    return tot / len(X)


def pgd_on_surrogate(model, x_start, x0, labels, targeted, steps, restarts=1):
    """PGD on the surrogate; restart 0 begins at x_start, later restarts at random points of the ball.
    Returns the best point per image (by surrogate margin)."""
    overall_x, overall_m = x_start.clone(), torch.full((len(x0),), -1e9, dtype=x0.dtype)
    for rs in range(restarts):
        if rs == 0:
            x = x_start.clone()
        else:
            x = (x0 + (torch.rand(x0.shape, dtype=x0.dtype) * 2 - 1) * EPS_SAFE).clamp(0, 1)
        best_x, best_m = x.clone(), torch.full((len(x),), -1e9, dtype=x.dtype)
        for step in range(steps):
            alpha = EPS_SAFE * (0.05 + 0.45 * (1 + np.cos(np.pi * step / steps)) / 2)
            x.requires_grad_(True)
            m = logit_margin(model(x), labels, targeted)
            g = torch.autograd.grad(m.sum(), x)[0]
            with torch.no_grad():
                better = m > best_m
                best_x[better] = x[better].detach()
                best_m = torch.where(better, m, best_m)
                x = x + alpha * g.sign()
                x = torch.max(torch.min(x, x0 + EPS_SAFE), x0 - EPS_SAFE).clamp(0, 1)
            x = x.detach()
        with torch.no_grad():
            m_final = logit_margin(model(best_x), labels, targeted)
        better = m_final > overall_m
        overall_x[better], overall_m[better] = best_x[better], m_final[better]
    return overall_x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=["qnn", "qcnn"], required=True)
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out-targeted", type=Path, required=True)
    ap.add_argument("--out-untargeted", type=Path, required=True)
    ap.add_argument("--explore", type=int, default=20, help="exploration batches (1 query/image each, split over both routes)")
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--fit0", type=int, default=250, help="Adam steps for the first fit")
    ap.add_argument("--fit", type=int, default=50, help="Adam steps per later refit")
    ap.add_argument("--pgd-steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed + 100 * args.run)
    data = load_inputs(args.family, "blackbox")
    ids, X0 = data["ids"].tolist(), data["images"]
    targets = data["targets"].astype(np.int64)
    N = len(ids)
    x0_by_id = dict(zip(ids, X0))
    x0_t = torch.from_numpy(X0)
    routes = {o: Route(args.family, o, args.run, args.work) for o in ("untargeted", "targeted")}
    t_start = time.time()
    comps = np.load(ROOT / "kit/preprocessing.npz")["components"][:8].reshape(8, 3, 32, 32)
    comp_sign = np.sign(comps)

    def tag(msg):
        print(f"[{args.family}/run-{args.run}] {msg}", flush=True)

    # ---- clean answers (same hidden model on both routes; pay on both so each route has its baseline)
    p_clean = {o: routes[o].query(ids, list(X0), x0_by_id) for o in routes}
    y_hidden = p_clean["untargeted"].argmax(1)
    labels = {"untargeted": y_hidden, "targeted": targets}
    tag(f"clean preds {{{', '.join(f'{CLASSES[c]}: {int((y_hidden == c).sum())}' for c in range(4))}}}")

    # ---- training set (pooled across both routes, includes earlier sessions) ----------------
    Xd, Pd = load_pooled_data(args.work, args.family, args.run)
    Xd, Pd = [Xd, X0], [Pd, p_clean["untargeted"]]

    def add(X, P):
        Xd.append(np.asarray(X, dtype=np.float64)); Pd.append(np.asarray(P, dtype=np.float64))

    # ---- per-objective state (restored from an earlier session if one exists) --------------------
    best_x = {o: X0.copy() for o in routes}
    best_m = {o: margin_from_probs(p_clean[o], labels[o], o == "targeted") for o in routes}
    hist = {o: [] for o in routes}
    best_init, sur, aborted = None, None, None
    state_path = Path(args.work) / f"state_{args.family}_run{args.run}.npz"
    if state_path.exists():
        with np.load(state_path) as z:
            for o in routes:
                better = z[f"m_{o}"] > best_m[o]
                best_x[o][better], best_m[o][better] = z[f"x_{o}"][better], z[f"m_{o}"][better]
        tag("restored best-so-far: " + ", ".join(f"{o} {int((best_m[o] > 0).sum())}/{N}" for o in routes))

    def save_state():
        np.savez(state_path, **{f"x_{o}": best_x[o] for o in routes}, **{f"m_{o}": best_m[o] for o in routes})

    try:
        # ---- exploration: random mixtures of the 8 fixed PCA directions ---------------------------
        for e in range(args.explore):
            o = "untargeted" if e % 2 == 0 else "targeted"
            a = rng.uniform(-1, 1, size=(N, 8, 1, 1, 1))
            delta = EPS_SAFE * np.clip((a * comp_sign[None]).sum(1), -1.0, 1.0)
            xe = np.clip(X0 + delta, 0.0, 1.0)
            add(xe, routes[o].query(ids, list(xe), x0_by_id))
        tag(f"exploration done: {sum(len(x) for x in Xd)} training points  ({time.time() - t_start:.0f}s)")

        # ---- surrogate initialisation: closest local hardened checkpoint --------------------------
        Xt = torch.from_numpy(np.concatenate(Xd)); Pt = torch.from_numpy(np.concatenate(Pd))
        best_init, best_loss = None, 1e9
        for r in range(5):
            cand = load_model(args.family, run=r, kind="hardened")
            l = dataset_loss(cand, Xt, Pt)
            if l < best_loss:
                best_init, best_loss = r, l
        sur = load_model(args.family, run=best_init, kind="hardened")
        tag(f"closest local checkpoint: hardened run-{best_init} (KL {best_loss:.4f}); fitting surrogate ...")
        last = fit(sur, Xt, Pt, args.fit0, 0.005, rng)
        tag(f"first fit done: train KL {dataset_loss(sur, Xt, Pt):.5f}  ({time.time() - t_start:.0f}s)")

        for r in range(args.rounds):
            for o, route in routes.items():
                targeted = o == "targeted"
                active = np.flatnonzero(best_m[o] <= DONE)
                active = np.array([i for i in active if route.remaining(ids[i]) > 1], dtype=int)
                if len(active) == 0:
                    continue
                lab = torch.from_numpy(labels[o][active]).long()
                x0a = x0_t[active]
                cands = []
                cands.append(pgd_on_surrogate(sur, torch.from_numpy(best_x[o][active]), x0a, lab, targeted, args.pgd_steps).numpy())
                cands.append(pgd_on_surrogate(sur, x0a.clone(), x0a, lab, targeted, args.pgd_steps, restarts=3).numpy())
                err = []
                with torch.no_grad():
                    claimed = max(int((logit_margin(sur(torch.from_numpy(c)), lab, targeted, cap=1e9) > 0).sum()) for c in cands)
                for cand in cands:
                    probs = route.query([ids[i] for i in active], list(cand), x0_by_id)
                    with torch.no_grad():
                        q = sur(torch.from_numpy(cand)).softmax(-1).numpy()
                    err.append(float(np.abs(q - probs).sum(1).mean()))
                    add(cand, probs)
                    mp = margin_from_probs(probs, labels[o][active], targeted)
                    for row, i in enumerate(active):
                        if mp[row] > best_m[o][i]:
                            best_m[o][i], best_x[o][i] = mp[row], cand[row]
                ns = int((best_m[o] > 0).sum())
                hist[o].append(ns)
                save_state()
                tag(f"round {r:2d} {o:10}: failing {len(active):2d}  hidden successes {ns:2d}/{N}  "
                    f"surrogate claims {claimed}/{len(active)}  L1 err {np.mean(err):.3f}  "
                    f"max q/img {max(route.charged(i) for i in ids)}  ({time.time() - t_start:.0f}s)")
            Xt = torch.from_numpy(np.concatenate(Xd)); Pt = torch.from_numpy(np.concatenate(Pd))
            fit(sur, Xt, Pt, args.fit, 0.003, rng)

    except BBAbort as exc:
        aborted = str(exc)
        tag(f"STOPPED EARLY by a server error; packaging the best result found so far. ({exc})")

    # ---- package ----------------------------------------------------------------------------------
    for o, route in routes.items():
        d = float(np.abs(best_x[o] - X0).max())
        assert np.isfinite(best_x[o]).all() and best_x[o].min() >= 0 and best_x[o].max() <= 1 and d <= EPS, d
        out_dir = args.out_targeted if o == "targeted" else args.out_untargeted
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"run-{args.run}.npz"
        if out.exists():
            out.unlink()
        with out.open("xb") as fh:
            np.savez_compressed(fh, ids=np.asarray(ids, dtype=str), images=best_x[o].astype(np.float64))
        rep = {"route": route.name, "images": N, "final_successes": int((best_m[o] > 0).sum()),
               "success_history": hist[o], "max_change": d,
               "max_queries_per_image": int(max(route.charged(i) for i in ids)),
               "total_queries": int(sum(route.charged(i) for i in ids)),
               "server_reported": route.last_server, "surrogate_init": f"hardened run-{best_init}",
               "training_points": int(sum(len(x) for x in Xd)), "seconds": round(time.time() - t_start)}
        (out_dir / f"bb_report_run{args.run}.json").write_text(json.dumps(rep, indent=2) + "\n")
        tag(f"DONE {o}: {rep['final_successes']}/{N} succeed on the hidden model; max change {d:.10f}; "
            f"queries total {rep['total_queries']}, max/img {rep['max_queries_per_image']}")
    if aborted:
        sys.exit(2)


if __name__ == "__main__":
    try:
        main()
    except BBAbort as exc:
        print(f"ABORTED: {exc}", flush=True)
        sys.exit(2)
