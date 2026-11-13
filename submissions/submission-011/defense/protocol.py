"""QCNN defense protocol (team mena-group-07): clean warm-up + class-balanced PGD adversarial fine-tuning.

fit()        Starts from the ORIGINAL checkpoint supplied by the organizer and fine-tunes ALL of its parameters on the
             approved training images only, in two phases:
               1. clean warm-up (pre_epochs, no attack): the original QCNN is under-trained (clean balanced accuracy only
                  about 0.83-0.88), so a few cheap clean epochs fix the classical head and circuit first;
               2. adversarial fine-tuning (epochs): every minibatch is replaced by PGD adversarial examples (radius
                  eps_num/255, random start, `steps` signed-gradient steps, step size 2.5*eps/steps, always inside the
                  radius and [0,1]).
             Both phases use a class-balanced cross-entropy (class weight (N/n_c)^cw_power; 'stop' has only 65 of 889
             images) and Adam with a fresh state and cosine decay; the linear classification head learns head_lr_mult
             times faster than the circuit. Deterministic for a given seed on CPU. Returns an empty JSON state.
preprocess() Identity: a pure training defense with no gradient masking, no randomness and no non-differentiable step,
             so adaptive attacks see exactly the deployed model.

Uses only the supplied training images/labels and the supplied seed. No network, no files, no evaluation data.
"""
import numpy as np
import torch
import torch.nn.functional as F

DEFAULTS = {"eps_num": 10.0, "steps": 3, "epochs": 30, "lr": 0.02, "adv_frac": 1.0,
            "cw_power": 0.75, "bs": 64, "lr_decay": True,
            "head_lr_mult": 5.0, "pre_epochs": 30, "pre_lr": 0.03}


def _pgd_train(model, x, y, eps, steps, gen):
    alpha = 2.5 * eps / steps
    xa = (x + (torch.rand(x.shape, generator=gen, dtype=x.dtype) * 2 - 1) * eps).clamp(0, 1)
    for _ in range(steps):
        xa.requires_grad_(True)
        loss = F.cross_entropy(model(xa), y)
        g = torch.autograd.grad(loss, xa)[0]
        xa = torch.max(torch.min(xa.detach() + alpha * g.sign(), x + eps), x - eps).clamp(0, 1)
    return xa.detach()


def _phase(model, X, y, cw, gen, epochs, lr, eps, steps, bs, head_mult, lr_decay, adv_frac=1.0):
    n = len(X)
    head_ids = {id(p) for p in model.head.parameters()}
    head = [p for p in model.parameters() if id(p) in head_ids]
    rest = [p for p in model.parameters() if id(p) not in head_ids]
    mults = [float(head_mult), 1.0]
    opt = torch.optim.Adam([{"params": head, "lr": lr * mults[0]}, {"params": rest, "lr": lr * mults[1]}])
    total = int(epochs) * ((n + bs - 1) // bs)
    step_i = 0
    for _ in range(int(epochs)):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb, yb = X[idx], y[idx]
            xin = xb
            if eps > 0:
                n_adv = int(round(len(xb) * adv_frac))
                xin = xb.clone()
                if n_adv:
                    xin[:n_adv] = _pgd_train(model, xb[:n_adv], yb[:n_adv], eps, steps, gen)
            decay = 0.5 * (1 + np.cos(np.pi * step_i / total)) if lr_decay else 1.0
            for g, m in zip(opt.param_groups, mults):
                g["lr"] = lr * m * decay
            opt.zero_grad()
            F.cross_entropy(model(xin), yb, weight=cw).backward()
            opt.step()
            step_i += 1


def fit(model, images, labels, *, seed, config):
    cfg = dict(DEFAULTS)
    cfg.update(config or {})
    gen = torch.Generator().manual_seed(int(seed))
    torch.manual_seed(int(seed))
    X = torch.as_tensor(images, dtype=torch.float64)
    y = torch.as_tensor(labels).long()
    counts = torch.bincount(y, minlength=4).double().clamp_min(1)
    cw = (counts.sum() / counts) ** float(cfg["cw_power"])
    cw = cw / (cw[y].mean())
    bs = int(cfg["bs"])
    if int(cfg["pre_epochs"]) > 0:      # clean warm-up phase (no attack): cheap, fixes under-training
        _phase(model, X, y, cw, gen, cfg["pre_epochs"], float(cfg["pre_lr"]), 0.0, 0, bs, cfg["head_lr_mult"], True)
    _phase(model, X, y, cw, gen, cfg["epochs"], float(cfg["lr"]), float(cfg["eps_num"]) / 255.0, int(cfg["steps"]),
           bs, cfg["head_lr_mult"], bool(cfg["lr_decay"]), float(cfg["adv_frac"]))
    model.eval()
    return {}


def preprocess(images, *, state, config):
    return images
