"""Query-safe black-box helper (team mena-group-07).

Guarantees:
  * the group token is read from GROUP_CREDENTIALS.json (or env) and is never printed or logged;
  * every (route, image id, exact pixel bytes) is paid for AT MOST ONCE (persistent cache);
  * per-image charge counters are kept per route and a hard safety cap stops us below 273;
  * NO automatic retries: any PredictionError aborts the run (a timed-out request may already
    have been charged, so those ids are conservatively counted as charged);
  * every request is appended to a ledger (route, n images, server-reported usage) for the write-up.
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from client.access import prediction_url  # noqa: E402
from client.prediction import PredictionError, predict  # noqa: E402

EPS = 8 / 255
EPS_SAFE = EPS - 1e-9          # stay strictly inside the pixel cap
PER_IMAGE_LIMIT = 273
SAFETY_SPARE = 3                # never use the last 3 queries of any image
CLASSES = ["speedlimit", "crosswalk", "trafficlight", "stop"]


class BBAbort(RuntimeError):
    pass


def load_credentials():
    url = os.environ.get("QAML_PREDICT_URL")
    token = os.environ.get("QAML_QUERY_TOKEN")
    if not (url and token):
        cred = json.loads((ROOT / "GROUP_CREDENTIALS.json").read_text())
        url, token = cred["QAML_PREDICT_URL"], cred["QAML_QUERY_TOKEN"]
    return url, token


def check_pixel_cap(x0, x):
    """Strict client-side guard: never send an image outside the cap or [0,1]."""
    d = np.abs(np.asarray(x, dtype=np.float64) - np.asarray(x0, dtype=np.float64)).max()
    if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1 or d > EPS:
        raise BBAbort(f"refusing to send an invalid image (max delta {d!r})")


class Route:
    """One metered grant: family x objective x run."""

    def __init__(self, family, objective, run, work):
        self.family, self.objective, self.run = family, objective, run
        self.name = f"{family}/{objective}/run-{run}"
        self.work = Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        tag = f"{family}_{objective}_run{run}"
        self.cache_path = self.work / f"cache_{tag}.json"
        self.count_path = self.work / f"count_{tag}.json"
        self.ledger_path = self.work / "ledger.jsonl"
        self.cache = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        self.count = json.loads(self.count_path.read_text()) if self.count_path.exists() else {}
        # The targeted and untargeted routes of one run serve the SAME hidden model, so the
        # (pixels, probabilities) pairs of both routes are pooled in one directory.
        self.data_dir = self.work / f"data_{family}_run{run}"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        base, self._token = load_credentials()
        self.url = prediction_url(base, family, objective, run)
        self.last_server = None

    @staticmethod
    def _key(img_id, image):
        h = hashlib.sha1(np.ascontiguousarray(image, dtype=np.float64).tobytes()).hexdigest()
        return f"{img_id}|{h}"

    def _save(self):
        self.cache_path.write_text(json.dumps(self.cache))
        self.count_path.write_text(json.dumps(self.count))

    def charged(self, img_id):
        return self.count.get(img_id, 0)

    def remaining(self, img_id):
        return PER_IMAGE_LIMIT - SAFETY_SPARE - self.charged(img_id)

    def query(self, ids, images, x0_by_id):
        """Return an (n,4) array of probabilities. Pays only for uncached (id, pixels)."""
        ids = [str(i) for i in ids]
        out = [None] * len(ids)
        todo = []
        for j, (i, im) in enumerate(zip(ids, images)):
            k = self._key(i, im)
            if k in self.cache:
                out[j] = self.cache[k]
            else:
                todo.append(j)
        if todo:
            for j in todo:
                check_pixel_cap(x0_by_id[ids[j]], images[j])
                if self.remaining(ids[j]) <= 0:
                    raise BBAbort(f"{self.name}: per-image safety cap reached for {ids[j]}")
            # a request needs distinct ids
            if len({ids[j] for j in todo}) != len(todo):
                raise BBAbort("duplicate ids inside one request")
            for start in range(0, len(todo), 128):
                chunk = todo[start:start + 128]
                cids = [ids[j] for j in chunk]
                cimgs = [np.asarray(images[j], dtype=np.float64).tolist() for j in chunk]
                # conservatively count as charged BEFORE sending (a timeout may still charge)
                for i in cids:
                    self.count[i] = self.count.get(i, 0) + 1
                self._save()
                t0 = time.time()
                try:
                    reply = predict(self.url, self._token, cids, cimgs)
                except PredictionError as exc:
                    self._log({"route": self.name, "n": len(cids), "error": str(exc)})
                    raise BBAbort(f"{self.name}: request failed ({exc}); NOT retrying") from None
                self.last_server = {"queries": reply.get("queries"), "budget": reply.get("budget")}
                self._log({"route": self.name, "n": len(cids), "seconds": round(time.time() - t0, 2),
                           "server_queries": reply.get("queries"), "server_budget": reply.get("budget")})
                for j, p in zip(chunk, reply["probabilities"]):
                    self.cache[self._key(ids[j], images[j])] = p
                    out[j] = p
                self._save()
                np.savez_compressed(
                    self.data_dir / f"b_{time.time_ns()}.npz",
                    images=np.asarray([images[j] for j in chunk], dtype=np.float32),
                    probs=np.asarray(reply["probabilities"], dtype=np.float64))
        return np.array(out, dtype=np.float64)

    def _log(self, row):
        row["t"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with self.ledger_path.open("a") as f:
            f.write(json.dumps(row) + "\n")


def margin_from_probs(p, label, targeted):
    """log-prob margin; > 0 means success. p: (n,4)."""
    p = np.clip(p, 1e-6, 1.0)
    lp = np.log(p)
    n = len(p)
    picked = lp[np.arange(n), label]
    other = lp.copy()
    other[np.arange(n), label] = -np.inf
    best_other = other.max(1)
    return picked - best_other if targeted else best_other - picked


def load_pooled_data(work, family, run):
    """All stored (pixels, probabilities) pairs for the hidden model of this family/run."""
    d = Path(work) / f"data_{family}_run{run}"
    xs, ps = [], []
    for f in sorted(d.glob("b_*.npz")):
        with np.load(f) as z:
            xs.append(z["images"].astype(np.float64))
            ps.append(z["probs"])
    if not xs:
        return np.zeros((0, 3, 32, 32)), np.zeros((0, 4))
    return np.concatenate(xs), np.concatenate(ps)
