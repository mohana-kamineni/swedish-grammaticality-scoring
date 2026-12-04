# Swedish Grammaticality Scoring (`ModernBERT-base` + SVR)

Controlled study evaluating whether linguistically grounded synthetic grammatical errors derived from **UD Swedish-Talbanken** improve continuous Swedish grammaticality scoring (`[0, 1]`) over a frozen `AI-Sweden-Models/ModernBERT-base` + `SVR` baseline.

## Deliverables & Pinned Revisions

- **GitHub repository:** [mohana-kamineni/swedish-grammaticality-scoring](https://github.com/mohana-kamineni/swedish-grammaticality-scoring)
- **Hugging Face model ID:** [`m-folder/modernbert-base-sv-grammaticality-svr`](https://huggingface.co/m-folder/modernbert-base-sv-grammaticality-svr) (E2-W selected model)
- **Hugging Face synthetic dataset ID:** [`m-folder/swedish-talbanken-synthetic-grammaticality`](https://huggingface.co/datasets/m-folder/swedish-talbanken-synthetic-grammaticality) (`CC BY-SA 4.0`)
- **Pinned base encoder:** [`AI-Sweden-Models/ModernBERT-base`](https://huggingface.co/AI-Sweden-Models/ModernBERT-base) @ `0bf738233da3c1bd32bc88cdbeb2c2c01dbac0eb` (149,655,232 parameters, Apache 2.0, research-only notice)
- **Pinned official starter repository:** [`nicher92/swedish_correctness_classifier`](https://github.com/nicher92/swedish_correctness_classifier) @ `a3f4f81b16694473f528975f20939e4ca586c88a`
- **Pinned Talbanken corpus:** [`UniversalDependencies/UD_Swedish-Talbanken`](https://github.com/UniversalDependencies/UD_Swedish-Talbanken) (`sv_talbanken-ud-train.conllu`) @ `0185ae1fb4728ae501bf2a329b958e6c6acb9c8d` (`CC BY-SA 4.0`)

## Inference

```bash
pip install -r requirements.txt
python predict.py --input test.jsonl --output scores.jsonl
```

- Input JSONL: `{"id": ..., "text": "..."}`
- Output JSONL: `{"id": ..., "score": <float in [0, 1]>}`
- `predict.py` uses frozen `AI-Sweden-Models/ModernBERT-base` (`max_length=128`, `batch_size=8`, attention-mask-weighted mean pooling on CPU) and the validation-selected **E2-W** regressor (`StandardScaler` + `SVR`). If `artifacts/selected_model/svr.joblib` is not present locally, `predict.py` automatically downloads `svr.joblib` from `m-folder/modernbert-base-sv-grammaticality-svr` and verifies its SHA256 digest (`a42d9f3d9793ac7110bbe4030efaead0553b07e83ddfe1e4c7a872bed31caf30`).

> **Security note:** `svr.joblib` uses Python `joblib`/`pickle` deserialization. `predict.py` restricts automatic loading to the intended repository and verifies the SHA256 digest of the default E2-W artifact before deserializing; custom `--model` files should only be loaded from trusted sources.

## Approach & Experimental Configurations

All models share the identical frozen encoder, pooling strategy, unweighted `StandardScaler()`, `SVR(C=1.0, kernel='rbf', epsilon=0.1)`, and `SEED=42`:

| Experiment | Training Data | Weighting |
|---|---|---|
| **E1** | `official_train` (`385` rows; `49.9%` good) | Uniform (`1.0`) |
| **E2** | `official_train` (`385`) + `synthetic_train` (`1,999`) = `2,384` rows (`83.85%` synthetic, `29.0%` good) | Uniform (`1.0`) |
| **E2-W** | Same `2,384` combined rows | Source-balanced **`svr__sample_weight`** (`official = 3.096104`, `synthetic = 0.596298`, mean `1.0`, `50%` total SVR weight per source; `StandardScaler` remains unweighted) |

- **Group-aware split:** `data/train.jsonl` (`478` rows, `319` groups) was split 80/20 by `group` before augmentation (`385` train / `93` val; `0` group or normalized-text overlap).
- **Synthetic dataset (`1,999` examples):** `500` clean Talbanken sentences (`0.95`), `1,000` single-error variants (`0.35–0.45`), and `499` 2–3 error variants (`0.05–0.25`) across 7 deterministic CoNLL-U rules (`en_ett_mismatch`, `adj_gender_agreement`, `def_after_det`, `v2_word_order`, `verb_inflection`, `missing_element`, `pronoun_case`). Scores are rule-based heuristics rather than human judgments.

## Validation & Official Test Results

**Model Selection (on `official_val.jsonl`, `n=93`):** Under the pre-registered criterion (highest validation Spearman correlation, tie tolerance `0.005`), **E2-W** was selected prior to test access (`0.3221` vs. E1 `0.3087` and E2 `0.2665`).

**Official Test Set (`n=120`; `60` good / `60` poor; no test `group` field):**

| Model | Val Spearman | Test Spearman [95% CI] | Test ROC-AUC | Test MAE [95% CI] | Test RMSE |
|---|---:|---:|---:|---:|---:|
| **E1** | `0.3087` | `0.3891` [`0.2255`, `0.5289`] | `0.6758` | `0.2611` [`0.2368`, `0.2853`] | `0.2922` |
| **E2** | `0.2665` | `0.3480` [`0.1745`, `0.5048`] | `0.6544` | `0.2690` [`0.2476`, `0.2921`] | `0.2957` |
| **E2-W** *(selected)* | **`0.3221`** | `0.3854` [`0.2175`, `0.5353`] | `0.6728` | `0.2629` [`0.2407`, `0.2860`] | `0.2921` |

- **Paired bootstrap differences (2,000 sentence-level resamples, `seed=42`, independence assumed):**
  - `E2 − E1`: Spearman diff `-0.0404` (`95% CI [-0.1856, +0.0995]`), MAE diff `+0.0078` (`[-0.0094, +0.0251]`).
  - `E2-W − E1`: Spearman diff `-0.0024` (`95% CI [-0.1282, +0.1201]`), MAE diff `+0.0016` (`[-0.0141, +0.0168]`).
- **Key finding:** Unweighted synthetic augmentation (`E2`) degraded both validation and test metrics due to domain/class-balance shift; source-balanced SVR weighting (`E2-W`) neutralized this degradation and performed on par with `E1`, with no statistically significant gain over `E1` on the 120-example test set.
- **Throughput (E2-W, `predict.py` on local HF cache, Intel Core Ultra 7 255H CPU, 16 threads, `batch_size=8`):** Official starter `evaluate.py` measured **`525 samples/min`** (`13.7s` end-to-end including model loading; initial HF weight download excluded). Separate 3-run median timing measured `13.101s` (`549.6 samples/min`).

## Reproduction from Scratch

Tested on **Python 3.13.7** (`torch==2.9.0+cpu`, CPU-only environment):

```bash
git clone https://github.com/mohana-kamineni/swedish-grammaticality-scoring.git
cd swedish-grammaticality-scoring
pip install -r requirements.txt

# 1. Fetch pinned official starter data and UD Swedish-Talbanken
python src/fetch_data.py

# 2. Create group-aware official splits and deterministic synthetic training data
python src/prepare_data.py
python src/verify_stage2.py

# 3. Extract and cache ModernBERT-base embeddings (optional --benchmark first)
python src/embeddings.py --benchmark --batch-size 8
python src/embeddings.py --extract-all --batch-size 8

# 4. Train E1, E2, E2-W and select best model on official_val.jsonl
python src/train.py

# 5. Evaluate on official test set (or run standalone predict.py)
python src/evaluate.py
python predict.py --input data/raw/test.jsonl --output scores.jsonl
```

## Limitations, Provenance & Disclosures

- **No native-speaker validation:** Quality audit of the 50-example stratified sample used deterministic structural checks and AI-assisted linguistic screening only; no human native-speaker validation was performed.
- **AI assistance disclosure:** Code structuring, experiment orchestration, and the 50-example linguistic audit screening were assisted by an AI coding assistant; all reported metrics and checks were executed locally and verified against tool outputs.
- **Data provenance & licensing:** Synthetic data derives from `UniversalDependencies/UD_Swedish-Talbanken` (`sv_talbanken-ud-train.conllu`, commit `0185ae1fb4728ae501bf2a329b958e6c6acb9c8d`) under **`CC BY-SA 4.0`** (Einarsson, 1976; Nivre & Megyesi, 2007; Nivre et al.). Official starter data (`nicher92/swedish_correctness_classifier`) has no repository `LICENSE` file and is **not** redistributed here; `src/fetch_data.py` downloads it directly from the upstream pinned commit for local reproduction.
- **Encoder notice:** `AI-Sweden-Models/ModernBERT-base` is licensed under `Apache 2.0` with the authors' notice that it is a *research artefact intended for research purposes*.
