"""QNN defense protocol (team mena-group-07): class-balanced PGD adversarial fine-tuning.

fit()        Starts from the ORIGINAL checkpoint supplied by the organizer and fine-tunes ALL of its parameters
             on the approved training images. Every minibatch is replaced by PGD adversarial examples (radius
             eps_num/255, random start, `steps` signed-gradient steps) and trained with a class-balanced
             cross-entropy (per-class weight (N/n_c)^cw_power): balanced accuracy is the metric and the 'stop'
             class has only 65 of 889 images. Adam with a fresh state, cosine learning-rate decay, deterministic
             for a given seed (CPU). Returns an empty JSON state.
preprocess() Identity. This is a pure training defense: no gradient masking, no randomness, no
             non-differentiable step, so adaptive attacks see exactly the model that is deployed.

Uses only the supplied training images/labels and the supplied seed. No network, no files, no evaluation data.
"""
import numpy as np
import torch
import torch.nn.functional as F

DEFAULTS = {"eps_num": 9.0, "steps": 5, "epochs": 30, "lr": 0.01, "adv_frac": 1.0,
            "cw_power": 0.5, "bs": 64, "lr_decay": True}


def _pgd_train(model, x, y, eps, steps, gen):
    alpha = 2.5 * eps / steps
    xa = (x + (torch.rand(x.shape, generator=gen, dtype=x.dtype) * 2 - 1) * eps).clamp(0, 1)
    for _ in range(steps):
        xa.requires_grad_(True)
        loss = F.cross_entropy(model(xa), y)
        g = torch.autograd.grad(loss, xa)[0]
        xa = torch.max(torch.min(xa.detach() + alpha * g.sign(), x + eps), x - eps).clamp(0, 1)
    return xa.detach()


def fit(model, images, labels, *, seed, config):
    cfg = dict(DEFAULTS)
    cfg.update(config or {})
    gen = torch.Generator().manual_seed(int(seed))
    torch.manual_seed(int(seed))
    X = torch.as_tensor(images, dtype=torch.float64)
    y = torch.as_tensor(labels).long()
    n = len(X)
    counts = torch.bincount(y, minlength=4).double().clamp_min(1)
    cw = (counts.sum() / counts) ** float(cfg["cw_power"])
    cw = cw / (cw[y].mean())                       # average per-sample weight = 1
    eps = float(cfg["eps_num"]) / 255.0
    bs = int(cfg["bs"])
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    total = int(cfg["epochs"]) * ((n + bs - 1) // bs)
    step_i = 0
    for _ in range(int(cfg["epochs"])):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb, yb = X[idx], y[idx]
            n_adv = int(round(len(xb) * float(cfg["adv_frac"])))
            xin = xb.clone()
            if n_adv and eps > 0:
                xin[:n_adv] = _pgd_train(model, xb[:n_adv], yb[:n_adv], eps, int(cfg["steps"]), gen)
            if cfg["lr_decay"]:
                for g in opt.param_groups:
                    g["lr"] = float(cfg["lr"]) * 0.5 * (1 + np.cos(np.pi * step_i / total))
            opt.zero_grad()
            loss = F.cross_entropy(model(xin), yb, weight=cw)
            loss.backward()
            opt.step()
            step_i += 1
    model.eval()
    return {}


def preprocess(images, *, state, config):
    return images
