"""Stage 2 deterministic structural verification, leakage check, and summary stats."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def normalize_text(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())


def main():
    root = Path(__file__).resolve().parent.parent
    proc = root / "data" / "processed"

    tr = [json.loads(l) for l in (proc / "official_train.jsonl").open(encoding="utf-8")]
    va = [json.loads(l) for l in (proc / "official_val.jsonl").open(encoding="utf-8")]
    sy = [json.loads(l) for l in (proc / "synthetic_train.jsonl").open(encoding="utf-8")]
    au = [json.loads(l) for l in (proc / "audit_sample_50.jsonl").open(encoding="utf-8")]

    tr_n = {normalize_text(r["text"]) for r in tr}
    va_n = {normalize_text(r["text"]) for r in va}
    sy_n = {normalize_text(r["text"]) for r in sy}
    sy_orig_n = {normalize_text(r["original_text"]) for r in sy}

    tr_g = {r["group"] for r in tr}
    va_g = {r["group"] for r in va}

    # Structural assertions
    assert len(tr_n) == len(tr), "Duplicate normalized texts in official_train"
    assert len(va_n) == len(va), "Duplicate normalized texts in official_val"
    assert len(sy_n) == len(sy), "Duplicate normalized texts in synthetic_train"
    assert len(tr_g & va_g) == 0, "Group overlap between train and val"
    assert len(tr_n & va_n) == 0, "Normalized text overlap between train and val"
    assert len(sy_n & tr_n) == 0, "Normalized text overlap between synthetic and train"
    assert len(sy_n & va_n) == 0, "Normalized text overlap between synthetic and val"
    assert len(sy_orig_n & tr_n) == 0, "Synthetic original_text overlap with train"
    assert len(sy_orig_n & va_n) == 0, "Synthetic original_text overlap with val"

    # Verify deterministic structural properties for every synthetic row
    struct_failures = []
    for r in sy:
        txt = r["text"].strip()
        if not txt or not txt.endswith(".") or not txt[0].isupper():
            struct_failures.append((r["id"], "punct_or_case"))
        if "  " in txt or " ." in txt or " ," in txt:
            struct_failures.append((r["id"], "whitespace_artifact"))
        if not (0.0 <= r["score"] <= 1.0):
            struct_failures.append((r["id"], "score_out_of_range"))
        if r["corruption_count"] == 0 and txt != r["original_text"]:
            struct_failures.append((r["id"], "clean_modified"))
        if r["corruption_count"] > 0 and txt == r["original_text"]:
            struct_failures.append((r["id"], "corrupted_unchanged"))
        if len(r["error_categories"]) != r["corruption_count"]:
            struct_failures.append((r["id"], "count_mismatch"))

    print("=== Leakage & Duplicate Verification ===")
    print(f"official_train: rows={len(tr)}, groups={len(tr_g)}, unique_norm={len(tr_n)}")
    print(f"official_val:   rows={len(va)}, groups={len(va_g)}, unique_norm={len(va_n)}")
    print(f"synthetic_train: rows={len(sy)}, unique_source_sent={len({r['source_sent_id'] for r in sy})}, unique_norm={len(sy_n)}")
    print("Group overlap (train, val):", len(tr_g & va_g))
    print("Norm text overlap (train, val):", len(tr_n & va_n))
    print("Norm text overlap (syn, train):", len(sy_n & tr_n))
    print("Norm text overlap (syn, val):", len(sy_n & va_n))
    print("Norm orig overlap (syn_orig, train):", len(sy_orig_n & tr_n))
    print("Norm orig overlap (syn_orig, val):", len(sy_orig_n & va_n))
    print("Structural check failures across all synthetic rows:", len(struct_failures), struct_failures[:10])

    print("\n=== Synthetic Score & Word Length Distribution ===")
    sc_all = np.array([r["score"] for r in sy])
    wc_all = np.array([len(r["text"].split()) for r in sy])
    print(f"All synthetic (n={len(sy)}): score mean={sc_all.mean():.4f} std={sc_all.std():.4f} min={sc_all.min():.2f} max={sc_all.max():.2f}; words mean={wc_all.mean():.1f} median={np.median(wc_all):.1f} min={wc_all.min()} max={wc_all.max()}")

    by_bucket = defaultdict(list)
    for r in sy:
        if r["corruption_count"] == 0:
            by_bucket["0-err: clean"].append(r)
        elif r["corruption_count"] == 1:
            cat = r["error_categories"][0]
            by_bucket[f"1-err: {cat}"].append(r)
        else:
            cnt = r["corruption_count"]
            by_bucket[f"{cnt}-err: multi"].append(r)

    for k in sorted(by_bucket):
        items = by_bucket[k]
        s = np.array([x["score"] for x in items])
        c_dist = sorted(Counter(round(float(x), 2) for x in s).items())
        print(f"  {k:28s}: n={len(items):4d} | mean={s.mean():.4f} std={s.std():.4f} | scores={c_dist}")

    print("\n=== Multi-error category participation ===")
    mc = Counter()
    for r in sy:
        if r["corruption_count"] >= 2:
            for c in r["error_categories"]:
                mc[c] += 1
    print(dict(sorted(mc.items())))

    print(f"\n=== Audit sample (n={len(au)}) ===")
    print("Audit buckets:", dict(sorted(Counter(r["audit_bucket"] for r in au).items())))


if __name__ == "__main__":
    main()
