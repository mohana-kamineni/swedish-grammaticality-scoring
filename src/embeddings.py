"""Shared frozen ModernBERT-base embedding extraction and caching (Stage 3)."""

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, set_seed

MODEL_ID = "AI-Sweden-Models/ModernBERT-base"
MODEL_REVISION = "0bf738233da3c1bd32bc88cdbeb2c2c01dbac0eb"
MAX_LENGTH = 128
POOLING = "attention_mask_mean"
DEFAULT_BATCH_SIZE = 8
SEED = 42


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_encoder(model_id: str = MODEL_ID, revision: str = MODEL_REVISION, local_files_only: bool = False):
    """Load pinned ModernBERT-base tokenizer and model on CPU in eval mode."""
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=local_files_only)
    model = AutoModel.from_pretrained(model_id, revision=revision, local_files_only=local_files_only)
    model = model.to("cpu").eval()
    return tok, model


@torch.inference_mode()
def embed_texts(
    texts: list[str],
    tok,
    model,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_length: int = MAX_LENGTH,
) -> tuple[np.ndarray, float]:
    """Extract attention-mask-weighted mean-pooled embeddings on CPU.

    Returns (embeddings [N, 768] float32, peak_rss_mb).
    """
    proc = psutil.Process(os.getpid())
    peak_rss = proc.memory_info().rss

    def collate(batch):
        return tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")

    chunks = []
    for enc in DataLoader(texts, batch_size=batch_size, shuffle=False, collate_fn=collate):
        ids = enc["input_ids"]
        mask = enc["attention_mask"]
        hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        mask_f = mask.unsqueeze(-1).float()
        pooled = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-9)
        chunks.append(pooled.cpu().numpy().astype(np.float32))
        rss = proc.memory_info().rss
        if rss > peak_rss:
            peak_rss = rss

    arr = np.concatenate(chunks, axis=0) if chunks else np.empty((0, model.config.hidden_size), dtype=np.float32)
    return arr, peak_rss / (1024 ** 2)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def run_benchmark(root: Path, batch_size: int) -> dict:
    """Benchmark 100 representative sentences from official_train + synthetic_train."""
    set_seed(SEED)
    proc = psutil.Process(os.getpid())
    rss_start_mb = proc.memory_info().rss / (1024 ** 2)

    off_tr = load_jsonl(root / "data" / "processed" / "official_train.jsonl")
    syn_tr = load_jsonl(root / "data" / "processed" / "synthetic_train.jsonl")

    rng = random.Random(SEED)
    sample_rows = rng.sample(off_tr, 25) + rng.sample(syn_tr, 75)
    texts = [r["text"] for r in sample_rows]

    t0_load = time.perf_counter()
    tok, model = load_encoder()
    load_sec = time.perf_counter() - t0_load
    rss_after_load_mb = proc.memory_info().rss / (1024 ** 2)

    # Warm-up 1 batch of 4 texts for stable CPU measurement
    _, _ = embed_texts(texts[:4], tok, model, batch_size=4)

    t0_inf = time.perf_counter()
    emb, peak_rss_mb = embed_texts(texts, tok, model, batch_size=batch_size)
    inf_sec = time.perf_counter() - t0_inf

    assert emb.shape == (100, 768) and np.isfinite(emb).all()
    throughput_sps = len(texts) / inf_sec
    throughput_spm = throughput_sps * 60.0
    total_target = 385 + 93 + 1999
    est_total_sec = total_target / throughput_sps

    report = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "device": "cpu",
        "torch_num_threads": torch.get_num_threads(),
        "batch_size": batch_size,
        "max_length": MAX_LENGTH,
        "pooling": POOLING,
        "n_benchmark": len(texts),
        "model_load_sec": round(load_sec, 3),
        "inference_sec": round(inf_sec, 3),
        "throughput_samples_per_sec": round(throughput_sps, 2),
        "throughput_samples_per_min": round(throughput_spm, 1),
        "rss_start_mb": round(rss_start_mb, 1),
        "rss_after_load_mb": round(rss_after_load_mb, 1),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "estimated_full_2477_sec": round(est_total_sec, 1),
    }
    print(json.dumps(report, indent=2))
    return report


def extract_and_cache_all(root: Path, batch_size: int) -> None:
    """Extract and cache official_train, official_val, and synthetic_train embeddings."""
    set_seed(SEED)
    tok, model = load_encoder()

    splits = {
        "official_train": root / "data" / "processed" / "official_train.jsonl",
        "official_val": root / "data" / "processed" / "official_val.jsonl",
        "synthetic_train": root / "data" / "processed" / "synthetic_train.jsonl",
    }

    art_dir = root / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    cache_meta = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "max_length": MAX_LENGTH,
        "pooling": POOLING,
        "batch_size": batch_size,
        "device": "cpu",
        "seed": SEED,
        "splits": {},
    }

    for name, path in splits.items():
        rows = load_jsonl(path)
        texts = [r["text"] for r in rows]
        ids = np.array([str(r["id"]) for r in rows])
        scores = np.array([float(r["score"]) for r in rows], dtype=np.float64)
        labels = np.array([str(r["label"]) for r in rows])

        t0 = time.perf_counter()
        emb, peak_rss_mb = embed_texts(texts, tok, model, batch_size=batch_size)
        elapsed = time.perf_counter() - t0

        # Integrity validations
        assert emb.ndim == 2 and emb.shape == (len(rows), 768), f"Unexpected shape {emb.shape}"
        assert np.isfinite(emb).all(), f"Non-finite values in {name}"
        assert np.isfinite(scores).all() and ((scores >= 0.0) & (scores <= 1.0)).all()
        assert len(ids) == len(rows) == len(scores) == len(labels)
        assert len(set(ids.tolist())) == len(rows), f"Duplicate IDs in {name}"

        out_npz = art_dir / f"embeddings_{name}.npz"
        np.savez(
            out_npz,
            embeddings=emb,
            ids=ids,
            scores=scores,
            labels=labels,
        )
        cache_meta["splits"][name] = {
            "path": str(out_npz.relative_to(root)),
            "source_path": str(path.relative_to(root)),
            "source_sha256": sha256_file(path),
            "cache_sha256": sha256_file(out_npz),
            "n_samples": len(rows),
            "shape": list(emb.shape),
            "dtype": str(emb.dtype),
            "extraction_sec": round(elapsed, 3),
            "throughput_samples_per_sec": round(len(rows) / elapsed, 2),
            "peak_rss_mb": round(peak_rss_mb, 1),
        }
        print(f"Cached {name}: shape={emb.shape}, finite=True, sec={elapsed:.2f}, peak_rss={peak_rss_mb:.1f} MB")

    with (art_dir / "embeddings_cache_meta.json").open("w", encoding="utf-8") as f:
        json.dump(cache_meta, f, indent=2)
    print("Saved embeddings_cache_meta.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--extract-all", action="store_true")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    if args.benchmark:
        run_benchmark(root, args.batch_size)
    if args.extract_all:
        extract_and_cache_all(root, args.batch_size)


if __name__ == "__main__":
    main()
