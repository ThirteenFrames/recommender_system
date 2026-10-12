"""Phase 1: export serving artifacts for Go into artifacts/serving/.

Files (Python and Go communicate only through these):
  manifest.json      format version, shapes, sha256 per file, provenance, parity checks
  user_emb.f32       float32 little-endian, row-major (n_users x dim); row = user_id
  item_emb.f32       float32 little-endian, row-major (n_items x dim); row = video_id
  known_users.json   user ids with a learned embedding; everyone else is cold -> popularity
  popularity.json    fallback ranking (video ids, best first) and their scores
  items.json         per video (row = video_id): author_id, tag ids (first = primary tag),
                     duration_ms (-1 if unknown)
  ranker.json        LightGBM ranker as a JSON dump (from scripts/train_ranker.py, if trained)

parity_checks in the manifest hold, for a few users, the exact top-10 by dot product and
the pre-rank top-10 of their top-1000 (no seen-filtering). ranker_parity holds feature
vectors and the Python ranker's probabilities. Go's tests must reproduce all of them.

Needs artifacts/mf/ from scripts/train_mf.py and scripts/tune_prerank.py.
Run from python/:  uv run python scripts/export_artifacts.py
"""

import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from recsys.baselines import popularity_counts
from recsys.config import ARTIFACTS_DIR
from recsys.data import load_processed
from recsys.evaluation import HISTORY_SPLITS
from recsys.prerank import prerank

FORMAT_VERSION = 1
MF_DIR = ARTIFACTS_DIR / "mf"
RANKER_DIR = ARTIFACTS_DIR / "ranker"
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
    prerank_cfg = json.loads((MF_DIR / "prerank.json").read_text())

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
    videos = load_processed("videos_basic").set_index("video_id").reindex(range(len(item_emb)))
    tags = videos["tag"].fillna("").map(lambda t: [int(x) for x in t.split(",") if x])
    durations = videos["video_duration"].fillna(-1)
    (OUT_DIR / "items.json").write_text(json.dumps([
        {"author_id": int(a), "tags": tg, "duration_ms": float(d)}
        for a, tg, d in zip(videos["author_id"], tags, durations)
    ]))

    rng = np.random.default_rng(0)
    parity = []
    for u in sorted(rng.choice(known, size=N_PARITY_USERS, replace=False).tolist()):
        scores = item_emb @ user_emb[u]
        top = np.argsort(-scores, kind="stable")[:PARITY_K]
        cands = np.argsort(-scores, kind="stable")[None, :prerank_cfg["retrieve_k"]]
        pre = prerank(cands, user_emb[[u]], item_emb, counts, prerank_cfg["weight_log_pop"], k=PARITY_K)[0]
        parity.append({"user_id": u, "top_items": top.tolist(), "top_scores": scores[top].round(6).tolist(),
                       "prerank_items": pre.tolist()})

    files = ["user_emb.f32", "item_emb.f32", "known_users.json", "popularity.json", "items.json"]
    ranker_meta, ranker_parity = None, []
    if (RANKER_DIR / "model.json").exists():
        shutil.copyfile(RANKER_DIR / "model.json", OUT_DIR / "ranker.json")
        files.append("ranker.json")
        ranker_meta = json.loads((RANKER_DIR / "meta.json").read_text())
        ranker_parity = json.loads((RANKER_DIR / "parity.json").read_text())
    else:
        (OUT_DIR / "ranker.json").unlink(missing_ok=True)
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
        "prerank": prerank_cfg,
        "files": {f: {"sha256": sha256(OUT_DIR / f), "bytes": (OUT_DIR / f).stat().st_size} for f in files},
        "parity_checks": parity,
        "ranker": ranker_meta,
        "ranker_parity": ranker_parity,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # Read back what Go will read, as a format check.
    for name, ref in (("user_emb.f32", user_emb), ("item_emb.f32", item_emb)):
        back = np.fromfile(OUT_DIR / name, dtype="<f4").reshape(ref.shape)
        assert np.array_equal(back, ref), name
    print(f"wrote {OUT_DIR}: {manifest['n_users']} users, {manifest['n_items']} items, dim {manifest['dim']}, "
          f"{len(known)} known users, popularity_{window}d, ranker: {'yes' if ranker_meta else 'none'}")


if __name__ == "__main__":
    main()
