"""Standalone CLI for Swedish grammatical correctness scoring (0 = poor, 1 = good)."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, set_seed

MODEL_ID = "AI-Sweden-Models/ModernBERT-base"
MODEL_REVISION = "0bf738233da3c1bd32bc88cdbeb2c2c01dbac0eb"
DEFAULT_HF_MODEL_REPO = "m-folder/modernbert-base-sv-grammaticality-svr"
EXPECTED_E2W_SHA256 = "a42d9f3d9793ac7110bbe4030efaead0553b07e83ddfe1e4c7a872bed31caf30"
MAX_LENGTH = 128
DEFAULT_BATCH_SIZE = 8
SEED = 42
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "selected_model" / "svr.joblib"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def resolve_regressor_path(model_arg: str | None, hf_repo: str) -> tuple[Path, bool]:
    """Return (local_joblib_path, verify_e2w_sha256)."""
    if model_arg is not None:
        return Path(model_arg), False
    if DEFAULT_MODEL_PATH.exists():
        return DEFAULT_MODEL_PATH, True
    downloaded = Path(hf_hub_download(repo_id=hf_repo, filename="svr.joblib"))
    return downloaded, True


def load_encoder(model_id: str = MODEL_ID, revision: str = MODEL_REVISION):
    """Load pinned ModernBERT-base tokenizer and model on CPU in eval mode."""
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModel.from_pretrained(model_id, revision=revision).to("cpu").eval()
    return tok, model


@torch.inference_mode()
def embed(texts: list[str], tok, model, batch_size: int = DEFAULT_BATCH_SIZE) -> np.ndarray:
    """Compute attention-mask-weighted mean-pooled embeddings on CPU."""
    def collate(batch):
        return tok(batch, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")

    chunks = []
    for enc in DataLoader(texts, batch_size=batch_size, shuffle=False, collate_fn=collate):
        ids = enc["input_ids"]
        mask = enc["attention_mask"]
        hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        mask_f = mask.unsqueeze(-1).float()
        pooled = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-9)
        chunks.append(pooled.cpu().numpy().astype(np.float32))
    if not chunks:
        return np.empty((0, model.config.hidden_size), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def main():
    parser = argparse.ArgumentParser(
        description="Score Swedish texts for grammatical correctness (0 = poor, 1 = good)."
    )
    parser.add_argument("--input", required=True, help="JSONL with {'id', 'text'} per line")
    parser.add_argument("--output", required=True, help="JSONL to write {'id', 'score'} per line")
    parser.add_argument(
        "--model",
        default=None,
        help="Optional path to trained SVR joblib pipeline (default: local E2-W or Hugging Face Hub fallback)",
    )
    parser.add_argument(
        "--hf-repo",
        default=DEFAULT_HF_MODEL_REPO,
        help="Hugging Face model repository used when local E2-W artifact is absent",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Inference batch size (default: 8)",
    )
    args = parser.parse_args()

    set_seed(SEED)
    with open(args.input, encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    reg_path, verify_hash = resolve_regressor_path(args.model, args.hf_repo)
    if verify_hash:
        actual = sha256_file(reg_path)
        if actual != EXPECTED_E2W_SHA256:
            raise ValueError(f"SVR artifact SHA256 mismatch: expected {EXPECTED_E2W_SHA256}, got {actual}")

    tok, model = load_encoder()
    regressor = joblib.load(reg_path)

    if rows:
        embeddings = embed([r["text"] for r in rows], tok, model, batch_size=args.batch_size)
        raw_scores = regressor.predict(embeddings)
        scores = np.clip(raw_scores, 0.0, 1.0)
    else:
        scores = np.empty((0,), dtype=np.float64)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row, score in zip(rows, scores):
            val = float(score)
            if not np.isfinite(val):
                raise ValueError(f"Non-finite prediction for id={row['id']}")
            f.write(json.dumps({"id": row["id"], "score": val}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
