"""Phase 1: export serving artifacts for Go into artifacts/serving/.

Files (Python and Go communicate only through these):
  manifest.json      format version, shapes, sha256 per file, provenance, parity checks
  user_emb.f32       float32 little-endian, row-major (n_users x dim); row = user_id
  item_emb.f32       float32 little-endian, row-major (n_items x dim); row = video_id
  known_users.json   user ids with a learned embedding; everyone else is cold -> popularity
  popularity.json    fallback ranking (video ids, best first) and their scores

parity_checks in the manifest hold, for a few users, the exact top-10 by dot product
(no seen-filtering). Go's loader tests must reproduce them.

Needs artifacts/mf/ from scripts/train_mf.py.
Run from python/:  uv run python scripts/export_artifacts.py
"""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from recsys.baselines import popularity_counts
from recsys.config import ARTIFACTS_DIR
from recsys.data import load_processed
from recsys.evaluation import HISTORY_SPLITS

FORMAT_VERSION = 1
MF_DIR = ARTIFACTS_DIR / "mf"
OUT_DIR = ARTIFACTS_DIR / "serving"
N_PARITY_USERS = 5
PARITY_K = 10


def write_f32(path: Path, arr: np.ndarray) -> None:
    np.ascontiguousarray(arr, dtype="<f4").tofile(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    mf_config = json.loads((MF_DIR / "config.json").read_text())
    user_emb = np.load(MF_DIR / "user_emb.npy").astype(np.float32)
    item_emb = np.load(MF_DIR / "item_emb.npy").astype(np.float32)
    known = np.load(MF_DIR / "known_users.npy").astype(np.int64)

    # Popularity fallback on the same history the embeddings were refitted on.
    window = int(mf_config["fallback"].removeprefix("popularity_").removesuffix("d"))
    std = load_processed("log_standard")
    history = std[std["split"].isin(HISTORY_SPLITS["test"])]
    counts = popularity_counts(history, len(item_emb), window)
    order = np.argsort(-counts, kind="stable")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_f32(OUT_DIR / "user_emb.f32", user_emb)
    write_f32(OUT_DIR / "item_emb.f32", item_emb)
    (OUT_DIR / "known_users.json").write_text(json.dumps(known.tolist()))
    (OUT_DIR / "popularity.json").write_text(json.dumps({
        "window_days": window,
        "items": order.tolist(),
        "scores": counts[order].astype(int).tolist(),
    }))

    rng = np.random.default_rng(0)
    parity = []
    for u in sorted(rng.choice(known, size=N_PARITY_USERS, replace=False).tolist()):
        scores = item_emb @ user_emb[u]
        top = np.argsort(-scores, kind="stable")[:PARITY_K]
        parity.append({"user_id": u, "top_items": top.tolist(), "top_scores": scores[top].round(6).tolist()})

    files = ["user_emb.f32", "item_emb.f32", "known_users.json", "popularity.json"]
    manifest = {
        "format_version": FORMAT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dim": int(item_emb.shape[1]),
        "n_users": int(user_emb.shape[0]),
        "n_items": int(item_emb.shape[0]),
        "dtype": "float32-le",
        "layout": "row-major; row index = id",
        "score": "dot(user_emb[user_id], item_emb[video_id]), higher is better",
        "mf": mf_config,
        "files": {f: {"sha256": sha256(OUT_DIR / f), "bytes": (OUT_DIR / f).stat().st_size} for f in files},
        "parity_checks": parity,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # Read back what Go will read, as a format check.
    for name, ref in (("user_emb.f32", user_emb), ("item_emb.f32", item_emb)):
        back = np.fromfile(OUT_DIR / name, dtype="<f4").reshape(ref.shape)
        assert np.array_equal(back, ref), name
    print(f"wrote {OUT_DIR}: {manifest['n_users']} users, {manifest['n_items']} items, dim {manifest['dim']}, "
          f"{len(known)} known users, popularity_{window}d")


if __name__ == "__main__":
    main()
