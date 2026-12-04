"""Stage 2 data preparation: group-aware official split and Talbanken synthetic augmentation."""

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SEED = 42
TALBANKEN_SHA = "0185ae1fb4728ae501bf2a329b958e6c6acb9c8d"
PROVENANCE = {
    "source_dataset": "UniversalDependencies/UD_Swedish-Talbanken",
    "file": "sv_talbanken-ud-train.conllu",
    "commit_sha": TALBANKEN_SHA,
    "license": "CC BY-SA 4.0",
}

# Frozen heuristic scoring scheme informed by official train.jsonl distribution.
# Single-error scores match official train.jsonl tiers:
#   0.45: mild local/pronoun errors
#   0.40: standard morphological agreement / gender / definiteness errors
#   0.35: core clause structure / verb inflection / missing grammatical elements
SINGLE_CATEGORY_SCORE = {
    "pronoun_case": 0.45,
    "en_ett_mismatch": 0.40,
    "adj_gender_agreement": 0.40,
    "def_after_det": 0.40,
    "v2_word_order": 0.35,
    "verb_inflection": 0.35,
    "missing_element": 0.35,
}


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def heuristic_score(categories: list[str]) -> float:
    """Deterministic heuristic score in [0.05, 0.95] (NOT human-calibrated)."""
    if not categories:
        return 0.95
    min_single = min(SINGLE_CATEGORY_SCORE[c] for c in categories)
    score = min_single - 0.15 * (len(categories) - 1)
    return round(max(0.05, min(0.95, score)), 2)


def create_official_split(raw_train_path: Path, out_dir: Path) -> tuple[list[dict], list[dict]]:
    rows = [json.loads(line) for line in raw_train_path.open(encoding="utf-8")]
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)

    group_ids = sorted(groups.keys())
    by_stratum = defaultdict(list)
    for g in group_ids:
        items = groups[g]
        lbls = tuple(sorted(x["label"] for x in items))
        if lbls == ("good", "poor"):
            poor_s = [x["score"] for x in items if x["label"] == "poor"][0]
            tier = "low" if poor_s <= 0.25 else ("mid" if poor_s <= 0.35 else "high")
            st = f"gp_{tier}"
        elif lbls == ("good",):
            st = "g_only"
        else:
            poor_s = items[0]["score"]
            tier = "low" if poor_s <= 0.25 else ("mid" if poor_s <= 0.35 else "high")
            st = f"p_{tier}"
        by_stratum[st].append(g)

    rng = np.random.RandomState(SEED)
    train_groups, val_groups = set(), set()
    for st in sorted(by_stratum):
        g_arr = list(by_stratum[st])
        rng.shuffle(g_arr)
        n_val = max(1, round(len(g_arr) * 0.2))
        val_groups.update(g_arr[:n_val])
        train_groups.update(g_arr[n_val:])

    assert not (train_groups & val_groups), "Group leakage detected"
    train_rows = [r for r in rows if r["group"] in train_groups]
    val_rows = [r for r in rows if r["group"] in val_groups]

    train_norm = {normalize_text(r["text"]) for r in train_rows}
    val_norm = {normalize_text(r["text"]) for r in val_rows}
    assert not (train_norm & val_norm), "Normalized text leakage between train and val"

    for name, subset in [("official_train.jsonl", train_rows), ("official_val.jsonl", val_rows)]:
        with (out_dir / name).open("w", encoding="utf-8") as f:
            for r in subset:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return train_rows, val_rows


def parse_conllu(path: Path):
    sents = []
    cur_meta, cur_toks = {}, []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                if cur_toks:
                    sents.append((cur_meta, cur_toks))
                cur_meta, cur_toks = {}, []
            elif line.startswith("# "):
                if " = " in line:
                    k, v = line[2:].split(" = ", 1)
                    cur_meta[k] = v
            elif not line.startswith("#"):
                cols = line.split("\t")
                if "-" in cols[0] or "." in cols[0]:
                    continue
                feats = {}
                if cols[5] != "_":
                    for kv in cols[5].split("|"):
                        if "=" in kv:
                            fk, fv = kv.split("=", 1)
                            feats[fk] = fv
                cur_toks.append({
                    "id": int(cols[0]),
                    "form": cols[1],
                    "lemma": cols[2],
                    "upos": cols[3],
                    "xpos": cols[4],
                    "feats": feats,
                    "head": int(cols[6]) if cols[6].isdigit() else 0,
                    "deprel": cols[7],
                    "misc": cols[9],
                })
    if cur_toks:
        sents.append((cur_meta, cur_toks))
    return sents


def reconstruct_text(toks: list[dict]) -> str:
    out = []
    for i, t in enumerate(toks):
        out.append(t["form"])
        if i < len(toks) - 1 and "SpaceAfter=No" not in t["misc"]:
            out.append(" ")
    return "".join(out)


def match_case(orig: str, new_low: str) -> str:
    if orig.istitle():
        return new_low[0].upper() + new_low[1:]
    if orig.isupper():
        return new_low.upper()
    return new_low


def build_lexicons(sents):
    verb_forms = defaultdict(Counter)
    adj_forms = defaultdict(Counter)
    noun_forms = defaultdict(Counter)
    for _, toks in sents:
        for t in toks:
            f = t["form"].lower()
            ft = t["feats"]
            if t["upos"] in ("VERB", "AUX"):
                verb_forms[(t["lemma"], ft.get("VerbForm"), ft.get("Tense"), ft.get("Voice"))][f] += 1
            elif t["upos"] == "ADJ":
                adj_forms[(t["lemma"], ft.get("Gender"), ft.get("Number"), ft.get("Definite"), ft.get("Degree"))][f] += 1
            elif t["upos"] == "NOUN":
                noun_forms[(t["lemma"], ft.get("Gender"), ft.get("Number"), ft.get("Definite"), ft.get("Case"))][f] += 1
    return verb_forms, adj_forms, noun_forms


def filter_clean_sentences(sents):
    bad_chars = {'"', "(", ")", "[", "]", ":", ";", "/", "«", "»", "...", "–", "*", "§", "+", "="}
    clean = []
    for meta, toks in sents:
        text = meta.get("text", "")
        if not text or not text.endswith(".") or not (5 <= len(toks) <= 28) or not text[0].isupper():
            continue
        if " - " in text or " ." in text or " ," in text or any(ch in text for ch in bad_chars):
            continue
        if any(" " in t["form"] for t in toks):
            continue
        if not any(t["upos"] in ("VERB", "AUX") and t["feats"].get("VerbForm") == "Fin" for t in toks):
            continue
        if reconstruct_text(toks) != text:
            continue
        clean.append((meta, toks))
    return clean


def find_candidates(toks, verb_forms, adj_forms, noun_forms):
    """Find non-overlapping linguistic corruption candidates per category."""
    by_id = {t["id"]: t for t in toks}
    children = defaultdict(list)
    for t in toks:
        children[t["head"]].append(t)

    cands = defaultdict(list)

    # 1. en_ett_mismatch
    for idx, t in enumerate(toks):
        if (
            t["upos"] == "DET"
            and t["lemma"] == "en"
            and t["form"].lower() in ("en", "ett")
            and t["feats"].get("Definite") == "Ind"
            and t["feats"].get("Number") == "Sing"
        ):
            h = by_id.get(t["head"])
            if (
                h
                and h["upos"] == "NOUN"
                and h["id"] > t["id"]
                and h["feats"].get("Gender") in ("Com", "Neut")
                and h["feats"].get("Number") == "Sing"
                and h["feats"].get("Definite") == "Ind"
            ):
                nf = "ett" if t["form"].lower() == "en" else "en"
                cands["en_ett_mismatch"].append({
                    "cat": "en_ett_mismatch",
                    "op": "replace",
                    "indices": [idx],
                    "np_head": h["id"],
                    "new_form": match_case(t["form"], nf),
                    "detail": f"{t['form']} -> {match_case(t['form'], nf)}",
                })

    # 2. adj_gender_agreement (attributive amod on singular indefinite noun)
    for idx, t in enumerate(toks):
        if (
            t["upos"] == "ADJ"
            and t["deprel"] == "amod"
            and t["feats"].get("Degree") == "Pos"
            and t["feats"].get("Definite") == "Ind"
            and t["feats"].get("Number") == "Sing"
        ):
            g = t["feats"].get("Gender")
            h = by_id.get(t["head"])
            if (
                g in ("Com", "Neut")
                and h
                and h["upos"] == "NOUN"
                and h["deprel"] != "fixed"
                and h["feats"].get("Gender") == g
                and h["feats"].get("Number") == "Sing"
                and h["feats"].get("Definite") == "Ind"
            ):
                opp = "Neut" if g == "Com" else "Com"
                opp_forms = adj_forms.get((t["lemma"], opp, "Sing", "Ind", "Pos"))
                if opp_forms:
                    nf = opp_forms.most_common(1)[0][0]
                    if nf != t["form"].lower() and nf.isalpha():
                        cands["adj_gender_agreement"].append({
                            "cat": "adj_gender_agreement",
                            "op": "replace",
                            "indices": [idx],
                            "np_head": h["id"],
                            "new_form": match_case(t["form"], nf),
                            "detail": f"{t['form']} -> {match_case(t['form'], nf)}",
                        })

    # 3. def_after_det (den/det/de + NOUN[Def] -> Ind form)
    for idx, t in enumerate(toks):
        if t["upos"] == "NOUN" and t["feats"].get("Definite") == "Def" and t["feats"].get("Case") == "Nom":
            dets = [c for c in children[t["id"]] if c["upos"] == "DET" and c["form"].lower() in ("den", "det", "de") and 0 < (t["id"] - c["id"]) <= 4]
            if dets:
                indef = noun_forms.get((t["lemma"], t["feats"].get("Gender"), t["feats"].get("Number"), "Ind", "Nom"))
                if indef:
                    nf = indef.most_common(1)[0][0]
                    if nf != t["form"].lower() and nf.isalpha():
                        cands["def_after_det"].append({
                            "cat": "def_after_det",
                            "op": "replace",
                            "indices": [idx],
                            "new_form": match_case(t["form"], nf),
                            "detail": f"{t['form']} -> {match_case(t['form'], nf)}",
                        })

    # 4. v2_word_order (fronted non-subject + V_fin + contiguous nsubj span <= 4)
    roots = [t for t in toks if t["head"] == 0 and t["upos"] in ("VERB", "AUX") and t["feats"].get("VerbForm") == "Fin"]
    if len(roots) == 1:
        root = roots[0]
        if root["id"] > 1 and toks[0]["form"].lower() not in ("kanske", "möjligen", "antagligen", "förmodligen"):
            left = [t for t in toks if t["id"] < root["id"]]
            has_punct_left = any(t["upos"] == "PUNCT" for t in left)
            has_content_left = any(t["deprel"] not in ("cc", "punct") for t in left)
            has_subj_left = any(c["deprel"] in ("nsubj", "nsubj:pass", "expl") and c["id"] < root["id"] for c in children[root["id"]])
            subjs = [c for c in children[root["id"]] if c["deprel"] in ("nsubj", "nsubj:pass", "expl") and c["id"] > root["id"]]
            if not has_punct_left and has_content_left and not has_subj_left and len(subjs) == 1:
                sub_ids, stack = set(), [subjs[0]["id"]]
                while stack:
                    cur = stack.pop()
                    sub_ids.add(cur)
                    for ch in children[cur]:
                        stack.append(ch["id"])
                min_s, max_s = min(sub_ids), max(sub_ids)
                if min_s == root["id"] + 1 and (max_s - min_s + 1) == len(sub_ids) and len(sub_ids) <= 4:
                    if not any(toks[i - 1]["upos"] == "PUNCT" for i in sub_ids):
                        span_idx = list(range(root["id"] - 1, max_s))
                        v_txt = toks[root["id"] - 1]["form"]
                        s_txt = " ".join(toks[i - 1]["form"] for i in range(min_s, max_s + 1))
                        cands["v2_word_order"].append({
                            "cat": "v2_word_order",
                            "op": "v2_swap",
                            "indices": span_idx,
                            "root_idx": root["id"] - 1,
                            "subj_start": min_s - 1,
                            "subj_end": max_s - 1,
                            "detail": f"'{v_txt} {s_txt}' -> '{s_txt} {v_txt}'",
                        })

    # 5. verb_inflection
    modals = {"kunna", "skola", "måste", "vilja", "böra", "få", "bruka"}
    for idx, t in enumerate(toks):
        if idx > 0 and t["upos"] == "VERB" and t["feats"].get("VerbForm") == "Inf" and t["feats"].get("Voice") == "Act":
            prev = toks[idx - 1]
            if prev["upos"] == "AUX" and prev["lemma"] in modals and prev["head"] == t["id"]:
                pres = verb_forms.get((t["lemma"], "Fin", "Pres", "Act"))
                if pres:
                    nf = pres.most_common(1)[0][0]
                    if nf != t["form"].lower() and nf.isalpha():
                        cands["verb_inflection"].append({
                            "cat": "verb_inflection",
                            "op": "replace",
                            "indices": [idx],
                            "new_form": match_case(t["form"], nf),
                            "detail": f"{t['form']} -> {match_case(t['form'], nf)} (modal+pres)",
                        })
        if idx > 0 and t["upos"] == "VERB" and t["feats"].get("VerbForm") == "Sup" and t["feats"].get("Voice") == "Act":
            prev = toks[idx - 1]
            if prev["upos"] == "AUX" and prev["lemma"] == "ha" and prev["form"].lower() in ("har", "hade") and prev["head"] == t["id"]:
                past = verb_forms.get((t["lemma"], "Fin", "Past", "Act"))
                if past:
                    nf = past.most_common(1)[0][0]
                    if nf != t["form"].lower() and nf.isalpha():
                        cands["verb_inflection"].append({
                            "cat": "verb_inflection",
                            "op": "replace",
                            "indices": [idx],
                            "new_form": match_case(t["form"], nf),
                            "detail": f"{t['form']} -> {match_case(t['form'], nf)} (ha+past)",
                        })
        if t["head"] == 0 and t["upos"] == "VERB" and t["feats"].get("VerbForm") == "Fin" and t["feats"].get("Mood") == "Ind" and t["feats"].get("Voice") == "Act":
            has_subj = any(c["deprel"] in ("nsubj", "nsubj:pass") for c in children[t["id"]])
            has_conj = any(c["deprel"] == "conj" for c in children[t["id"]])
            if has_subj and not has_conj:
                inf = verb_forms.get((t["lemma"], "Inf", None, "Act"))
                if inf:
                    nf = inf.most_common(1)[0][0]
                    if nf != t["form"].lower() and nf.isalpha():
                        cands["verb_inflection"].append({
                            "cat": "verb_inflection",
                            "op": "replace",
                            "indices": [idx],
                            "new_form": match_case(t["form"], nf),
                            "detail": f"{t['form']} -> {match_case(t['form'], nf)} (fin->inf)",
                        })

    # 6. missing_element (missing copula är/var OR missing initial expletive Det)
    for idx, t in enumerate(toks):
        if t["upos"] in ("AUX", "VERB") and t["lemma"] == "vara" and t["deprel"] == "cop" and t["form"].lower() in ("är", "var") and t["feats"].get("VerbForm") == "Fin":
            h_tok = toks[t["head"] - 1] if t["head"] > 0 else None
            if h_tok and h_tok["head"] == 0 and h_tok["upos"] in ("ADJ", "NOUN") and not any(c["deprel"] == "conj" for c in children[h_tok["id"]]):
                if any(c["deprel"] in ("nsubj", "expl") for c in children[h_tok["id"]]) and idx > 0:
                    cands["missing_element"].append({
                        "cat": "missing_element",
                        "op": "delete",
                        "indices": [idx],
                        "detail": f"dropped copula '{t['form']}'",
                    })
    if toks[0]["form"].lower() == "det" and toks[0]["deprel"] == "expl" and toks[1]["upos"] in ("VERB", "AUX") and toks[1]["feats"].get("VerbForm") == "Fin":
        cands["missing_element"].append({
            "cat": "missing_element",
            "op": "delete_first",
            "indices": [0, 1],
            "detail": f"dropped expletive '{toks[0]['form']}'",
        })

    # 7. pronoun_case (strict Nom <-> Acc on core arguments)
    swap = {"jag": "mig", "mig": "jag", "han": "honom", "honom": "han", "hon": "henne", "henne": "hon", "vi": "oss", "oss": "vi", "de": "dem", "dem": "de"}
    for idx, t in enumerate(toks):
        fl = t["form"].lower()
        if t["upos"] == "PRON" and fl in swap:
            if t["deprel"] == "nsubj" and t["feats"].get("Case") == "Nom":
                nf = match_case(t["form"], swap[fl])
                cands["pronoun_case"].append({
                    "cat": "pronoun_case",
                    "op": "replace",
                    "indices": [idx],
                    "new_form": nf,
                    "detail": f"{t['form']} -> {nf}",
                })
            elif t["deprel"] in ("obj", "iobj", "obl") and t["feats"].get("Case") == "Acc":
                cases = [c["form"].lower() for c in children[t["id"]] if c["deprel"] == "case"]
                if not any(c in ("än", "som") for c in cases):
                    nf = match_case(t["form"], swap[fl])
                    cands["pronoun_case"].append({
                        "cat": "pronoun_case",
                        "op": "replace",
                        "indices": [idx],
                        "new_form": nf,
                        "detail": f"{t['form']} -> {nf}",
                    })

    return cands


def apply_edits(toks: list[dict], edits: list[dict]) -> str:
    """Apply a list of disjoint edits to tokens and reconstruct text."""
    new_toks = [dict(t) for t in toks]
    to_delete = set()

    # First apply in-place replacements and mark deletions
    v2_edit = None
    for ed in edits:
        if ed["op"] == "replace":
            new_toks[ed["indices"][0]]["form"] = ed["new_form"]
        elif ed["op"] == "delete":
            d_idx = ed["indices"][0]
            to_delete.add(d_idx)
            # Transfer SpaceAfter=No to the previous kept token if deleting right before punctuation
            if d_idx > 0 and "SpaceAfter=No" in new_toks[d_idx]["misc"]:
                if "SpaceAfter=No" not in new_toks[d_idx - 1]["misc"]:
                    new_toks[d_idx - 1]["misc"] = "SpaceAfter=No"
        elif ed["op"] == "delete_first":
            to_delete.add(0)
            nxt = new_toks[1]["form"]
            new_toks[1]["form"] = nxt[0].upper() + nxt[1:]
        elif ed["op"] == "v2_swap":
            v2_edit = ed

    # Apply V2 swap before removing deleted tokens (indices refer to original list)
    if v2_edit is not None:
        r_idx = v2_edit["root_idx"]
        s_start = v2_edit["subj_start"]
        s_end = v2_edit["subj_end"]
        # Transfer SpaceAfter=No between original boundary (s_end) and new boundary (r_idx)
        subj_end_sa = "SpaceAfter=No" in new_toks[s_end]["misc"]
        root_sa = "SpaceAfter=No" in new_toks[r_idx]["misc"]
        new_toks[s_end]["misc"] = "SpaceAfter=No" if root_sa else "_"
        new_toks[r_idx]["misc"] = "SpaceAfter=No" if subj_end_sa else "_"
        # Reorder: prefix + subj_span + [root] + suffix
        order = list(range(0, r_idx)) + list(range(s_start, s_end + 1)) + [r_idx] + list(range(s_end + 1, len(new_toks)))
        kept = [new_toks[i] for i in order if i not in to_delete]
    else:
        kept = [new_toks[i] for i in range(len(new_toks)) if i not in to_delete]

    return reconstruct_text(kept)


def generate_synthetic(clean_sents, verb_forms, adj_forms, noun_forms, excluded_norm_texts):
    rng = random.Random(SEED)

    # Precompute candidates and exclude any sentence colliding with official train/val
    pool = []
    for meta, toks in clean_sents:
        txt = meta["text"]
        if normalize_text(txt) in excluded_norm_texts:
            continue
        cands = find_candidates(toks, verb_forms, adj_forms, noun_forms)
        pool.append((meta["sent_id"], txt, toks, cands))

    rng.shuffle(pool)

    # Allocate disjoint sentences for multi-error (500), single-error (1000), and clean (500)
    used_sent_ids = set()
    synthetic_rows = []

    # 1. Multi-error (target 500: ~350 with 2 errors, ~150 with 3 errors)
    multi_candidates = []
    for sid, txt, toks, cands in pool:
        cats = [c for c, lst in cands.items() if lst]
        if len(cats) >= 2:
            multi_candidates.append((sid, txt, toks, cands))

    multi_2_target, multi_3_target = 350, 150
    multi_2_count, multi_3_count = 0, 0

    for sid, txt, toks, cands in multi_candidates:
        if multi_2_count >= multi_2_target and multi_3_count >= multi_3_target:
            break
        want_k = 3 if (multi_3_count < multi_3_target and len(cands) >= 3) else 2
        if want_k == 2 and multi_2_count >= multi_2_target:
            continue

        # Greedily select `want_k` edits from distinct categories with disjoint token indices
        cat_keys = list(cands.keys())
        rng.shuffle(cat_keys)
        chosen_edits = []
        used_idx = set()
        used_np_heads = set()
        for ck in cat_keys:
            opts = list(cands[ck])
            rng.shuffle(opts)
            for ed in opts:
                idx_set = set(ed["indices"])
                np_h = ed.get("np_head")
                if not (idx_set & used_idx) and (np_h is None or np_h not in used_np_heads):
                    chosen_edits.append(ed)
                    used_idx |= idx_set
                    if np_h is not None:
                        used_np_heads.add(np_h)
                    break
            if len(chosen_edits) == want_k:
                break

        if len(chosen_edits) < 2:
            continue
        if want_k == 3 and len(chosen_edits) < 3 and multi_2_count >= multi_2_target:
            continue

        corrupted = apply_edits(toks, chosen_edits)
        if normalize_text(corrupted) == normalize_text(txt) or normalize_text(corrupted) in excluded_norm_texts:
            continue

        cats_used = [e["cat"] for e in chosen_edits]
        used_sent_ids.add(sid)
        if len(chosen_edits) == 3:
            multi_3_count += 1
        else:
            multi_2_count += 1
        synthetic_rows.append({
            "id": f"syn_{len(synthetic_rows)+1:04d}",
            "source_sent_id": sid,
            "original_text": txt,
            "text": corrupted,
            "error_categories": cats_used,
            "error_details": [e["detail"] for e in chosen_edits],
            "corruption_count": len(cats_used),
            "score": heuristic_score(cats_used),
            "label": "poor",
            "provenance": PROVENANCE,
        })

    # 2. Single-error (target 1000, balanced across the 7 categories)
    cats_all = sorted(SINGLE_CATEGORY_SCORE.keys())
    per_cat_target = {c: 145 for c in cats_all}  # 7 * 145 = 1015 max; stop at 1000
    cat_counts = Counter()
    remaining_pool = [(sid, txt, toks, cands) for sid, txt, toks, cands in pool if sid not in used_sent_ids]

    # Sort pass: fill rarer categories first so every category gets fair representation
    cat_freq = Counter()
    for _, _, _, cands in remaining_pool:
        for c in cands:
            cat_freq[c] += 1
    cats_ordered = sorted(cats_all, key=lambda c: cat_freq[c])

    single_rows = []
    for c in cats_ordered:
        for sid, txt, toks, cands in remaining_pool:
            if len(single_rows) >= 1000 or cat_counts[c] >= per_cat_target[c]:
                break
            if sid in used_sent_ids or c not in cands:
                continue
            ed = rng.choice(cands[c])
            corrupted = apply_edits(toks, [ed])
            if normalize_text(corrupted) == normalize_text(txt) or normalize_text(corrupted) in excluded_norm_texts:
                continue
            used_sent_ids.add(sid)
            cat_counts[c] += 1
            single_rows.append({
                "id": "",
                "source_sent_id": sid,
                "original_text": txt,
                "text": corrupted,
                "error_categories": [c],
                "error_details": [ed["detail"]],
                "corruption_count": 1,
                "score": heuristic_score([c]),
                "label": "poor",
                "provenance": PROVENANCE,
            })

    # Top up to 1000 if any rarer category had < 145 examples
    if len(single_rows) < 1000:
        for sid, txt, toks, cands in remaining_pool:
            if len(single_rows) >= 1000:
                break
            if sid in used_sent_ids or not cands:
                continue
            avail = [c for c in cats_ordered if c in cands]
            # Pick least represented category available in this sentence
            c = min(avail, key=lambda x: cat_counts[x])
            ed = rng.choice(cands[c])
            corrupted = apply_edits(toks, [ed])
            if normalize_text(corrupted) == normalize_text(txt) or normalize_text(corrupted) in excluded_norm_texts:
                continue
            used_sent_ids.add(sid)
            cat_counts[c] += 1
            single_rows.append({
                "id": "",
                "source_sent_id": sid,
                "original_text": txt,
                "text": corrupted,
                "error_categories": [c],
                "error_details": [ed["detail"]],
                "corruption_count": 1,
                "score": heuristic_score([c]),
                "label": "poor",
                "provenance": PROVENANCE,
            })

    for sr in single_rows:
        sr["id"] = f"syn_{len(synthetic_rows)+1:04d}"
        synthetic_rows.append(sr)

    # 3. Clean original sentences (target 500 from remaining unused clean sentences)
    clean_count = 0
    for sid, txt, _, _ in remaining_pool:
        if clean_count >= 500:
            break
        if sid in used_sent_ids:
            continue
        used_sent_ids.add(sid)
        clean_count += 1
        synthetic_rows.append({
            "id": f"syn_{len(synthetic_rows)+1:04d}",
            "source_sent_id": sid,
            "original_text": txt,
            "text": txt,
            "error_categories": [],
            "error_details": [],
            "corruption_count": 0,
            "score": heuristic_score([]),
            "label": "good",
            "provenance": PROVENANCE,
        })

    return synthetic_rows


def main():
    root = Path(__file__).resolve().parent.parent
    raw_train = root / "data" / "raw" / "train.jsonl"
    conllu = root / "data" / "external" / "ud_swedish_talbanken" / "sv_talbanken-ud-train.conllu"
    proc_dir = root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    train_rows, val_rows = create_official_split(raw_train, proc_dir)
    excluded = {normalize_text(r["text"]) for r in train_rows + val_rows}

    sents = parse_conllu(conllu)
    verb_forms, adj_forms, noun_forms = build_lexicons(sents)
    clean_sents = filter_clean_sentences(sents)

    synthetic = generate_synthetic(clean_sents, verb_forms, adj_forms, noun_forms, excluded)

    # Deduplicate any accidental identical corrupted texts deterministically
    seen_norm = set()
    deduped = []
    for r in synthetic:
        nt = normalize_text(r["text"])
        if nt in seen_norm:
            continue
        seen_norm.add(nt)
        deduped.append(r)
    for idx, r in enumerate(deduped, 1):
        r["id"] = f"syn_{idx:04d}"

    syn_path = proc_dir / "synthetic_train.jsonl"
    with syn_path.open("w", encoding="utf-8") as f:
        for r in deduped:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Export stratified 50-sample quality audit across clean, all 7 single categories, and multi-error
    rng = random.Random(SEED)
    buckets = defaultdict(list)
    for r in deduped:
        if r["corruption_count"] == 0:
            buckets["clean"].append(r)
        elif r["corruption_count"] == 1:
            buckets[f"single:{r['error_categories'][0]}"].append(r)
        else:
            buckets[f"multi:{r['corruption_count']}"].append(r)

    # 10 buckets total: 5 examples per bucket = 50 stratified audit examples
    audit_sample = []
    for bname in sorted(buckets):
        items = list(buckets[bname])
        rng.shuffle(items)
        for ex in items[:5]:
            audit_sample.append({"audit_bucket": bname, **ex})

    audit_path = proc_dir / "audit_sample_50.jsonl"
    with audit_path.open("w", encoding="utf-8") as f:
        for r in audit_sample:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Official split: train={len(train_rows)}, val={len(val_rows)}")
    print(f"Talbanken clean pool: {len(clean_sents)} / {len(sents)}")
    print(f"Synthetic generated: {len(deduped)} (removed dups: {len(synthetic) - len(deduped)})")
    print("Synthetic breakdown by corruption_count:", Counter(r["corruption_count"] for r in deduped))
    print("Synthetic single-error breakdown:", Counter(r["error_categories"][0] for r in deduped if r["corruption_count"] == 1))
    print(f"Audit sample exported: {len(audit_sample)} across {len(buckets)} buckets")


if __name__ == "__main__":
    main()
