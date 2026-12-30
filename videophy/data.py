"""Pinned inputs, conservative URL join and equivalent local table readers."""

import csv
import hashlib
from pathlib import Path
from urllib.request import urlopen

import pyarrow as pa
import pyarrow.parquet as pq

SOURCES = {
    "human": (
        "videophy_test_public",
        "7841cc96c45b068eba84f42b95494530a8502b06",
        "15bf81d7f188c0c8fb6f5a122d811ce8ff5b4acb4a9b96ce5eb15aa03ca38a7d",
    ),
    "auto": (
        "videophy_autoeval_scores",
        "3209a0d69702be8672e6fb76f505c5197a694439",
        "6fc6e1b861fed4566680211931ccbef42d58ad7e591ff0590e558234183f8079",
    ),
}


def load(folder, name, offline):
    dataset, rev, sha = SOURCES[name]
    path = Path(folder) / f"{name}.csv"
    if path.is_file():
        raw = path.read_bytes()
    elif offline:
        raise FileNotFoundError(f"{path} missing. Run once without --offline.")
    else:
        url = f"https://huggingface.co/datasets/videophysics/{dataset}/resolve/{rev}/{dataset}.csv"
        for attempt in range(3):
            try:
                with urlopen(url, timeout=45) as stream:
                    raw = stream.read(2_000_000)
                if hashlib.sha256(raw).hexdigest() == sha:
                    break
            except OSError:
                if attempt == 2:
                    raise
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(
            f"Unexpected contents for {path}. Check the pinned upstream revision."
        )
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(raw)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index(rows):
    out = {}
    for r in rows:
        key = r["video_url"]
        if not key or key in out:
            raise ValueError("Missing or duplicate video URL")
        out[key] = r
    return out


def join(human, auto):
    h, a = index(human), index(auto)
    audit = dict(
        human=len(h),
        auto=len(a),
        human_only=len(h.keys() - a.keys()),
        auto_only=len(a.keys() - h.keys()),
        caption_mismatch=0,
    )
    rows, keys = [], set()
    for url in sorted(h.keys() & a.keys()):
        truth, pred = h[url], a[url]
        prompt, model = truth["caption"], truth["source"]
        same = prompt == pred["caption"]
        audit["caption_mismatch"] += int(not same)
        if not prompt or not model or (prompt, model) in keys:
            raise ValueError("Invalid or repeated prompt-generator pair")
        keys.add((prompt, model))
        sa, pc = float(pred["sa"]), float(pred["pc"])
        human_pair = (int(truth["majority_sa"]), int(truth["majority_pc"]))
        if not (0 <= sa <= 1 and 0 <= pc <= 1 and set(human_pair) <= {0, 1}):
            raise ValueError("Invalid model score or label")
        rows.append(
            dict(
                clip_id=hashlib.sha256(url.encode()).hexdigest()[:16],
                prompt=prompt,
                generator=model,
                sa=sa,
                pc=pc,
                exact=same,
                passed=human_pair[0] * human_pair[1],
            )
        )
    if not rows or len({r["clip_id"] for r in rows}) != len(rows):
        raise ValueError("No matches or ambiguous clip IDs")
    audit["matched"] = len(rows)
    audit["exact"] = len(rows) - audit["caption_mismatch"]
    return rows, audit


def assign_folds(rows, k=5):
    prompts = sorted({r["prompt"] for r in rows})
    if not 2 <= k <= len(prompts):
        raise ValueError("Need at least one prompt per fold")
    folds = {p: i % k for i, p in enumerate(prompts)}
    return [dict(r, fold=folds[r["prompt"]]) for r in rows]


def _key(rows):
    return sorted(rows, key=lambda r: r["clip_id"])


def materialize(rows, root):
    """Compare equality of filtered examples, not performance on a tiny dataset."""
    import lancedb

    table = pa.Table.from_pylist(rows)
    path = Path(root) / "candidates.parquet"
    pq.write_table(table, path)
    db = lancedb.connect(str(Path(root) / "lance"))
    lt = db.create_table("candidates", table)
    if lt.count_rows() != len(rows):
        raise ValueError("LanceDB row count mismatch")
    scans = 0
    for fold in sorted({r["fold"] for r in rows}):
        for op in ["=", "!="]:
            # This benchmark uses scalar filtering, no vector search or indexes.
            lp = (
                lt.search()
                .where(f"exact = true AND fold {op} {fold}")
                .limit(len(rows))
                .to_arrow()
            )
            pp = pq.read_table(path, filters=[("exact", "=", True), ("fold", op, fold)])
            expected = [
                r for r in rows if r["exact"] and ((r["fold"] == fold) == (op == "="))
            ]
            if not _key(lp.to_pylist()) == _key(pp.to_pylist()) == _key(expected):
                raise ValueError(f"Filtered data disagree at fold {fold} {op}")
            scans += 1
    return _key(lt.to_arrow().to_pylist()), _key(pq.read_table(path).to_pylist()), scans
