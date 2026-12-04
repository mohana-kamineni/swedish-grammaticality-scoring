"""Stage 3 SVR training (E1, E2, E2-W) and validation-based model selection."""

import json
import platform
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import scipy
import sklearn
import torch
import transformers
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

SEED = 42

# Selection rule frozen before inspecting validation results:
# Primary: highest validation Spearman correlation.
# Tie-breaker (within 0.005 Spearman): higher validation ROC-AUC, then lower MAE.
SPEARMAN_TIE_TOL = 0.005


def load_cached_split(art_dir: Path, name: str) -> dict:
    z = np.load(art_dir / f"embeddings_{name}.npz", allow_pickle=False)
    emb = z["embeddings"]
    ids = z["ids"]
    scores = z["scores"]
    labels = z["labels"]
    assert emb.ndim == 2 and emb.shape[1] == 768
    assert np.isfinite(emb).all() and np.isfinite(scores).all()
    assert len(emb) == len(ids) == len(scores) == len(labels)
    return {"X": emb, "ids": ids, "y": scores, "labels": labels}


def evaluate_predictions(y_true: np.ndarray, labels: np.ndarray, y_pred_raw: np.ndarray) -> dict:
    y_pred = np.clip(y_pred_raw, 0.0, 1.0)
    is_good = (labels == "good").astype(int)
    is_poor = labels == "poor"
    good_mask = labels == "good"

    return {
        "spearman": float(spearmanr(y_true, y_pred).correlation),
        "roc_auc": float(roc_auc_score(is_good, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mean_pred": float(np.mean(y_pred)),
        "std_pred": float(np.std(y_pred)),
        "mae_good": float(mean_absolute_error(y_true[good_mask], y_pred[good_mask])),
        "mae_poor": float(mean_absolute_error(y_true[is_poor], y_pred[is_poor])),
        "mean_pred_good": float(np.mean(y_pred[good_mask])),
        "mean_pred_poor": float(np.mean(y_pred[is_poor])),
        "min_pred": float(np.min(y_pred)),
        "max_pred": float(np.max(y_pred)),
    }


def dependency_versions() -> dict:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }


def select_best_model(results: list[dict]) -> dict:
    """Apply pre-registered selection rule on validation metrics."""
    best_spearman = max(r["val_metrics"]["spearman"] for r in results)
    near_best = [r for r in results if (best_spearman - r["val_metrics"]["spearman"]) <= SPEARMAN_TIE_TOL]
    near_best.sort(
        key=lambda r: (
            round(r["val_metrics"]["roc_auc"], 6),
            -round(r["val_metrics"]["mae"], 6),
            round(r["val_metrics"]["spearman"], 6),
        ),
        reverse=True,
    )
    return near_best[0]


def main():
    np.random.seed(SEED)
    root = Path(__file__).resolve().parent.parent
    art_dir = root / "artifacts"
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    cache_meta = json.loads((art_dir / "embeddings_cache_meta.json").open(encoding="utf-8").read())
    off_tr = load_cached_split(art_dir, "official_train")
    off_va = load_cached_split(art_dir, "official_val")
    syn_tr = load_cached_split(art_dir, "synthetic_train")

    n_off = len(off_tr["y"])
    n_syn = len(syn_tr["y"])
    n_comb = n_off + n_syn

    # Source-balanced weights for E2-W: official=50%, synthetic=50%, mean(weights)=1.0
    w_off = n_comb / (2.0 * n_off)
    w_syn = n_comb / (2.0 * n_syn)
    e2w_weights = np.concatenate([
        np.full(n_off, w_off, dtype=np.float64),
        np.full(n_syn, w_syn, dtype=np.float64),
    ])
    assert np.isclose(e2w_weights.mean(), 1.0), f"Weight mean {e2w_weights.mean()}"
    assert np.isclose(e2w_weights[:n_off].sum(), e2w_weights[n_off:].sum()), "Source weight balance mismatch"

    X_comb = np.concatenate([off_tr["X"], syn_tr["X"]], axis=0)
    y_comb = np.concatenate([off_tr["y"], syn_tr["y"]], axis=0)

    experiments = [
        {
            "name": "E1",
            "description": "Frozen ModernBERT-base + StandardScaler + SVR on official_train only",
            "X": off_tr["X"],
            "y": off_tr["y"],
            "sample_weight": None,
            "train_splits": ["official_train"],
            "n_official": n_off,
            "n_synthetic": 0,
            "n_total": n_off,
            "good_fraction": float((off_tr["labels"] == "good").mean()),
            "weighting": "uniform (all 1.0)",
        },
        {
            "name": "E2",
            "description": "Frozen ModernBERT-base + StandardScaler + SVR on official_train + synthetic_train (equal weights)",
            "X": X_comb,
            "y": y_comb,
            "sample_weight": None,
            "train_splits": ["official_train", "synthetic_train"],
            "n_official": n_off,
            "n_synthetic": n_syn,
            "n_total": n_comb,
            "good_fraction": float((np.concatenate([off_tr["labels"], syn_tr["labels"]]) == "good").mean()),
            "weighting": "uniform (all 1.0)",
        },
        {
            "name": "E2-W",
            "description": "Frozen ModernBERT-base + StandardScaler + SVR on official_train + synthetic_train (50/50 source-balanced svr__sample_weight)",
            "X": X_comb,
            "y": y_comb,
            "sample_weight": e2w_weights,
            "train_splits": ["official_train", "synthetic_train"],
            "n_official": n_off,
            "n_synthetic": n_syn,
            "n_total": n_comb,
            "good_fraction": float((np.concatenate([off_tr["labels"], syn_tr["labels"]]) == "good").mean()),
            "weighting": f"source-balanced svr__sample_weight (official={w_off:.6f}, synthetic={w_syn:.6f}, mean=1.0)",
        },
    ]

    deps = dependency_versions()
    results = []
    val_preds_dump = {}

    for exp in experiments:
        pipe = make_pipeline(StandardScaler(), SVR(C=1.0, kernel="rbf", epsilon=0.1))
        t0 = time.perf_counter()
        if exp["sample_weight"] is None:
            pipe.fit(exp["X"], exp["y"])
        else:
            # StandardScaler procedure remains identical; sample_weight applies to SVR fit
            pipe.fit(exp["X"], exp["y"], svr__sample_weight=exp["sample_weight"])
        train_sec = time.perf_counter() - t0

        val_raw = pipe.predict(off_va["X"])
        val_metrics = evaluate_predictions(off_va["y"], off_va["labels"], val_raw)
        val_preds_dump[exp["name"]] = np.clip(val_raw, 0.0, 1.0).tolist()

        model_path = art_dir / f"{exp['name'].lower().replace('-', '')}_svr.joblib"
        joblib.dump(pipe, model_path)
        size_bytes = model_path.stat().st_size

        cfg = {
            "experiment": exp["name"],
            "description": exp["description"],
            "seed": SEED,
            "encoder": {
                "model_id": cache_meta["model_id"],
                "model_revision": cache_meta["model_revision"],
                "pooling": cache_meta["pooling"],
                "max_length": cache_meta["max_length"],
            },
            "regressor": {
                "pipeline": ["StandardScaler()", "SVR(C=1.0, kernel='rbf', epsilon=0.1)"],
                "weighting": exp["weighting"],
            },
            "training_data": {
                "splits": exp["train_splits"],
                "n_official": exp["n_official"],
                "n_synthetic": exp["n_synthetic"],
                "n_total": exp["n_total"],
                "good_fraction": round(exp["good_fraction"], 4),
                "dataset_sha256": {
                    s: cache_meta["splits"][s]["source_sha256"] for s in exp["train_splits"]
                },
            },
            "train_runtime_sec": round(train_sec, 4),
            "artifact_path": str(model_path.relative_to(root)),
            "artifact_size_bytes": size_bytes,
            "val_metrics": val_metrics,
            "dependencies": deps,
        }
        cfg_path = art_dir / f"{exp['name'].lower().replace('-', '')}_config.json"
        with cfg_path.open("w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

        results.append(cfg)
        print(
            f"{exp['name']:4s} | Spearman={val_metrics['spearman']:.4f} | ROC-AUC={val_metrics['roc_auc']:.4f} | "
            f"MAE={val_metrics['mae']:.4f} (good={val_metrics['mae_good']:.4f}, poor={val_metrics['mae_poor']:.4f}) | "
            f"RMSE={val_metrics['rmse']:.4f} | mean_pred={val_metrics['mean_pred']:.4f} | "
            f"train={train_sec:.3f}s | size={size_bytes/1024:.1f} KB"
        )

    winner = select_best_model(results)
    sel_dir = art_dir / "selected_model"
    sel_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / winner["artifact_path"], sel_dir / "svr.joblib")
    with (sel_dir / "model_config.json").open("w", encoding="utf-8") as f:
        json.dump(winner, f, indent=2)

    summary = {
        "selection_rule": f"Highest validation Spearman (tie tolerance={SPEARMAN_TIE_TOL}, tie-break ROC-AUC then MAE)",
        "selected_experiment": winner["experiment"],
        "val_true_mean": float(np.mean(off_va["y"])),
        "val_true_good_mean": float(np.mean(off_va["y"][off_va["labels"] == "good"])),
        "val_true_poor_mean": float(np.mean(off_va["y"][off_va["labels"] == "poor"])),
        "experiments": results,
    }
    with (reports_dir / "stage3_validation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with (reports_dir / "stage3_val_predictions.json").open("w", encoding="utf-8") as f:
        json.dump({"ids": off_va["ids"].tolist(), "y_true": off_va["y"].tolist(), "labels": off_va["labels"].tolist(), "preds": val_preds_dump}, f, indent=2)

    print(f"\nSelected model: {winner['experiment']} -> copied to artifacts/selected_model/svr.joblib")


if __name__ == "__main__":
    main()
