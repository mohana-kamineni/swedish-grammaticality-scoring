"""Stage 4 frozen evaluation on untouched official test set + paired bootstrap CIs."""

import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score

SEED = 42
N_BOOTSTRAP = 2000


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def run_predict_cli(repo_root: Path, inp_path: Path, out_path: Path, model_path: Path | None = None) -> tuple[float, list[dict]]:
    """Run predict.py as an external subprocess and time end-to-end execution."""
    cmd = [sys.executable, str(repo_root / "predict.py"), "--input", str(inp_path), "--output", str(out_path)]
    if model_path is not None:
        cmd.extend(["--model", str(model_path)])
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(repo_root), check=True)
    elapsed = time.perf_counter() - t0
    preds = [json.loads(line) for line in out_path.open(encoding="utf-8")]
    return elapsed, preds


def verify_output_contract(test_rows: list[dict], pred_rows: list[dict]) -> None:
    """Strictly verify ID ordering, 1-to-1 coverage, finiteness, and [0, 1] bounds."""
    assert len(pred_rows) == len(test_rows), f"Row count mismatch: {len(pred_rows)} vs {len(test_rows)}"
    assert [r["id"] for r in pred_rows] == [r["id"] for r in test_rows], "Input ID ordering not preserved!"
    for r in pred_rows:
        assert set(r.keys()) == {"id", "score"}, f"Unexpected keys: {r.keys()}"
        s = r["score"]
        assert isinstance(s, (int, float)) and np.isfinite(s) and (0.0 <= s <= 1.0), f"Invalid score: {s}"


def compute_metrics(y_true: np.ndarray, is_good: np.ndarray, y_pred: np.ndarray, group_ids: list | None = None) -> dict:
    good_m = is_good == 1
    poor_m = is_good == 0
    out = {
        "spearman": float(spearmanr(y_true, y_pred).correlation),
        "roc_auc": float(roc_auc_score(is_good, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mean_pred": float(np.mean(y_pred)),
        "std_pred": float(np.std(y_pred)),
        "mae_good": float(mean_absolute_error(y_true[good_m], y_pred[good_m])),
        "mae_poor": float(mean_absolute_error(y_true[poor_m], y_pred[poor_m])),
        "mean_pred_good": float(np.mean(y_pred[good_m])),
        "mean_pred_poor": float(np.mean(y_pred[poor_m])),
        "min_pred": float(np.min(y_pred)),
        "max_pred": float(np.max(y_pred)),
    }
    if group_ids is not None:
        by_grp = defaultdict(dict)
        for idx, g in enumerate(group_ids):
            lbl = "good" if is_good[idx] == 1 else "poor"
            by_grp[g][lbl] = idx
        pairs = [(d["good"], d["poor"]) for d in by_grp.values() if "good" in d and "poor" in d]
        if pairs:
            ok = sum(1 for gi, pi in pairs if y_pred[gi] > y_pred[pi])
            out["pair_count"] = len(pairs)
            out["pair_accuracy"] = float(ok / len(pairs))
    return out


def bootstrap_ci(arr: np.ndarray) -> dict:
    valid = arr[np.isfinite(arr)]
    lo, hi = np.percentile(valid, [2.5, 97.5]) if len(valid) > 0 else (float("nan"), float("nan"))
    return {
        "mean": float(np.mean(valid)) if len(valid) > 0 else float("nan"),
        "ci_95_low": float(lo),
        "ci_95_high": float(hi),
        "valid_resamples": int(len(valid)),
        "total_resamples": int(len(arr)),
    }


def run_paired_bootstrap(
    y_true: np.ndarray,
    preds_map: dict[str, np.ndarray],
    group_ids: list | None,
) -> dict:
    rng = np.random.RandomState(SEED)
    n = len(y_true)

    if group_ids is not None:
        by_grp = defaultdict(list)
        for idx, g in enumerate(group_ids):
            by_grp[g].append(idx)
        units = [np.array(by_grp[g], dtype=int) for g in sorted(by_grp)]
        unit_mode = f"group-level ({len(units)} unique groups)"
    else:
        units = [np.array([i], dtype=int) for i in range(n)]
        unit_mode = f"sentence-level ({n} examples, independence assumed)"

    n_units = len(units)
    names = list(preds_map.keys())
    mae_boots = {k: np.empty(N_BOOTSTRAP, dtype=np.float64) for k in names}
    sp_boots = {k: np.empty(N_BOOTSTRAP, dtype=np.float64) for k in names}

    for b in range(N_BOOTSTRAP):
        chosen_u = rng.randint(0, n_units, size=n_units)
        idx = np.concatenate([units[u] for u in chosen_u])
        yb = y_true[idx]
        for k in names:
            pb = preds_map[k][idx]
            mae_boots[k][b] = np.mean(np.abs(yb - pb))
            if np.std(yb) == 0.0 or np.std(pb) == 0.0:
                sp_boots[k][b] = np.nan
            else:
                sp_boots[k][b] = float(spearmanr(yb, pb).correlation)

    summary = {"resampling_unit": unit_mode, "n_resamples": N_BOOTSTRAP, "seed": SEED, "models": {}, "differences": {}}
    for k in names:
        summary["models"][k] = {
            "mae": bootstrap_ci(mae_boots[k]),
            "spearman": bootstrap_ci(sp_boots[k]),
        }
    for comp in ["E2", "E2-W"]:
        summary["differences"][f"{comp}_minus_E1"] = {
            "mae_diff": bootstrap_ci(mae_boots[comp] - mae_boots["E1"]),
            "spearman_diff": bootstrap_ci(sp_boots[comp] - sp_boots["E1"]),
        }
    return summary


def main():
    root = Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "raw"
    proc_dir = root / "data" / "processed"
    art_dir = root / "artifacts"
    rep_dir = root / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)

    test_path = raw_dir / "test.jsonl"
    labels_path = raw_dir / "test_labels.jsonl"

    test_rows = [json.loads(l) for l in test_path.open(encoding="utf-8")]
    label_rows = [json.loads(l) for l in labels_path.open(encoding="utf-8")]
    labels_by_id = {r["id"]: r for r in label_rows}
    assert [r["id"] for r in test_rows] and set(labels_by_id.keys()) == {r["id"] for r in test_rows}

    has_group = all("group" in r and r["group"] is not None for r in label_rows)
    group_ids = [labels_by_id[r["id"]]["group"] for r in test_rows] if has_group else None
    y_true = np.array([float(labels_by_id[r["id"]]["score"]) for r in test_rows], dtype=np.float64)
    is_good = np.array([1 if labels_by_id[r["id"]]["label"] == "good" else 0 for r in test_rows], dtype=int)

    # 1. Run predict.py CLI for E1, E2, and 3x for default E2-W
    model_specs = [
        ("E1", art_dir / "e1_svr.joblib", rep_dir / "test_scores_e1.jsonl", 1),
        ("E2", art_dir / "e2_svr.joblib", rep_dir / "test_scores_e2.jsonl", 1),
        ("E2-W", None, rep_dir / "test_scores_e2w.jsonl", 3),  # None -> default CLI (E2-W)
    ]

    metrics_out = {}
    timings_out = {}
    preds_map = {}

    for name, m_path, out_path, reps in model_specs:
        rep_times = []
        last_preds = None
        for r_idx in range(reps):
            elapsed, pred_rows = run_predict_cli(root, test_path, out_path, model_path=m_path)
            verify_output_contract(test_rows, pred_rows)
            rep_times.append(elapsed)
            last_preds = pred_rows

        y_pred = np.array([r["score"] for r in last_preds], dtype=np.float64)
        preds_map[name] = y_pred
        metrics_out[name] = compute_metrics(y_true, is_good, y_pred, group_ids=group_ids)
        med_sec = float(np.median(rep_times))
        timings_out[name] = {
            "runs_sec": [round(t, 3) for t in rep_times],
            "median_sec": round(med_sec, 3),
            "median_samples_per_min": round(len(test_rows) / med_sec * 60.0, 1),
        }
        print(
            f"{name:4s} | Spearman={metrics_out[name]['spearman']:.4f} | ROC-AUC={metrics_out[name]['roc_auc']:.4f} | "
            f"MAE={metrics_out[name]['mae']:.4f} | RMSE={metrics_out[name]['rmse']:.4f} | "
            f"median_time={med_sec:.3f}s ({timings_out[name]['median_samples_per_min']:.0f} samples/min)"
        )

    # 2. Paired bootstrap 95% CIs
    boot = run_paired_bootstrap(y_true, preds_map, group_ids=group_ids)

    # 3. Post-freeze normalized exact-text overlap audit
    test_norm = {normalize_text(r["text"]) for r in test_rows}
    tr_rows = [json.loads(l) for l in (proc_dir / "official_train.jsonl").open(encoding="utf-8")]
    va_rows = [json.loads(l) for l in (proc_dir / "official_val.jsonl").open(encoding="utf-8")]
    sy_rows = [json.loads(l) for l in (proc_dir / "synthetic_train.jsonl").open(encoding="utf-8")]

    overlap_audit = {
        "test_unique_norm": len(test_norm),
        "overlap_with_official_train": sorted(test_norm & {normalize_text(r["text"]) for r in tr_rows}),
        "overlap_with_official_val": sorted(test_norm & {normalize_text(r["text"]) for r in va_rows}),
        "overlap_with_synthetic_text": sorted(test_norm & {normalize_text(r["text"]) for r in sy_rows}),
        "overlap_with_synthetic_original_text": sorted(test_norm & {normalize_text(r["original_text"]) for r in sy_rows}),
    }

    # 4. Brief error analysis on test set
    p_e1, p_e2, p_e2w = preds_map["E1"], preds_map["E2"], preds_map["E2-W"]
    good_idx = np.where(is_good == 1)[0]
    poor_idx = np.where(is_good == 0)[0]

    def row_view(i):
        r = test_rows[i]
        lb = labels_by_id[r["id"]]
        return {
            "id": r["id"],
            "text": r["text"],
            "true_score": float(lb["score"]),
            "label": lb["label"],
            "E1": round(float(p_e1[i]), 4),
            "E2": round(float(p_e2[i]), 4),
            "E2-W": round(float(p_e2w[i]), 4),
        }

    error_analysis = {
        "worst_good_underpredictions_e2w": [row_view(i) for i in sorted(good_idx, key=lambda i: p_e2w[i])[:5]],
        "worst_poor_overpredictions_e2w": [row_view(i) for i in sorted(poor_idx, key=lambda i: -p_e2w[i])[:5]],
        "largest_e2w_improvements_over_e1": [
            row_view(i)
            for i in sorted(range(len(test_rows)), key=lambda i: abs(y_true[i] - p_e1[i]) - abs(y_true[i] - p_e2w[i]), reverse=True)[:4]
        ],
        "largest_e2w_regressions_vs_e1": [
            row_view(i)
            for i in sorted(range(len(test_rows)), key=lambda i: abs(y_true[i] - p_e2w[i]) - abs(y_true[i] - p_e1[i]), reverse=True)[:4]
        ],
    }

    report = {
        "test_set_info": {
            "n_examples": len(test_rows),
            "n_good": int(np.sum(is_good == 1)),
            "n_poor": int(np.sum(is_good == 0)),
            "has_group_ids": has_group,
            "true_mean": float(np.mean(y_true)),
            "true_std": float(np.std(y_true)),
            "true_good_mean": float(np.mean(y_true[is_good == 1])),
            "true_poor_mean": float(np.mean(y_true[is_good == 0])),
            "test_labels_keys": sorted(list(label_rows[0].keys())),
        },
        "environment": {
            "device": "cpu",
            "torch_num_threads": torch.get_num_threads(),
            "batch_size": 8,
            "max_length": 128,
            "encoder": "AI-Sweden-Models/ModernBERT-base",
            "encoder_revision": "0bf738233da3c1bd32bc88cdbeb2c2c01dbac0eb",
            "note": "Initial HF download excluded; model weights loaded from local HF cache.",
        },
        "metrics": metrics_out,
        "timings": timings_out,
        "bootstrap_ci_95": boot,
        "overlap_audit": overlap_audit,
        "error_analysis": error_analysis,
    }

    with (rep_dir / "stage4_evaluation_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("\nSaved reports/stage4_evaluation_report.json")


if __name__ == "__main__":
    main()
