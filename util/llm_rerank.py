import re
import time
from typing import Callable, Dict, List, Tuple

import requests


def _safe_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "\n".join([str(v) for v in value if v is not None])
    return str(value)

def _trim(text: str, max_chars: int = 1500) -> str:
    if text is None:
        return ""
    t = str(text)
    return t if len(t) <= max_chars else t[:max_chars]


def _extract_bug_fields(bug: Dict) -> Dict[str, str]:
    """Extract fields consistently; supports varying dataset key names.
    Priority: summary -> short_desc; product/component may be absent.
    """
    summary = bug.get("summary")
    if not summary:
        summary = bug.get("short_desc")
    description = bug.get("description")
    # On some datasets description may be a list
    if isinstance(description, list):
        description = "\n".join([str(x) for x in description if x])
    product = bug.get("product") or bug.get("product_name") or bug.get("prod")
    component = bug.get("component") or bug.get("comp")
    return {
        "summary": _trim(_safe_text(summary)),
        "description": _trim(_safe_text(description)),
        "product": _trim(_safe_text(product)),
        "component": _trim(_safe_text(component)),
    }


def _build_prompt_simple(anchor_bug: Dict, cand_bug: Dict) -> str:
    # Minimal, earlier style prompt (more conservative)
    a = _extract_bug_fields(anchor_bug)
    b = _extract_bug_fields(cand_bug)
    anchor_sum = a["summary"]
    anchor_desc = a["description"]
    anchor_prod = a["product"]
    anchor_comp = a["component"]
    cand_sum = b["summary"]
    cand_desc = b["description"]
    cand_prod = b["product"]
    cand_comp = b["component"]
    return (
        "You are given two bug reports (A and B). Decide the probability that they are duplicates of the same issue.\n"
        "Respond with ONLY a single number between 0 and 1 on the first line. Do not output any other text.\n\n"
        "Report A - Product/Component: " + anchor_prod + " / " + anchor_comp + "\n"
        "Report A - Summary:\n" + anchor_sum + "\n"
        "Report A - Description:\n" + anchor_desc + "\n\n"
        "Report B - Product/Component: " + cand_prod + " / " + cand_comp + "\n"
        "Report B - Summary:\n" + cand_sum + "\n"
        "Report B - Description:\n" + cand_desc + "\n\n"
        "Answer:" 
    )


def _build_prompt(anchor_bug: Dict, cand_bug: Dict) -> str:
    # Rich prompt (more guidance)
    a = _extract_bug_fields(anchor_bug)
    b = _extract_bug_fields(cand_bug)
    anchor_sum = a["summary"]
    anchor_desc = a["description"]
    anchor_prod = a["product"]
    anchor_comp = a["component"]
    cand_sum = b["summary"]
    cand_desc = b["description"]
    cand_prod = b["product"]
    cand_comp = b["component"]

    return (
        "You are given two bug reports (A and B). Decide the probability that they describe the SAME underlying bug (are duplicates).\n"
        "Focus on concrete failure symptoms, error messages, steps to reproduce, stack traces, and configuration.\n"
        "Same product/component is a stronger signal; mere broad topic similarity is not sufficient.\n"
        "Respond with ONLY a single number between 0 and 1 on the first line. Do not output any other text.\n\n"
        "Report A - Product/Component: " + anchor_prod + " / " + anchor_comp + "\n"
        "Report A - Summary:\n" + anchor_sum + "\n"
        "Report A - Description:\n" + anchor_desc + "\n\n"
        "Report B - Product/Component: " + cand_prod + " / " + cand_comp + "\n"
        "Report B - Summary:\n" + cand_sum + "\n"
        "Report B - Description:\n" + cand_desc + "\n\n"
        "Answer:" 
    )


_FLOAT_PATTERN = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _extract_float(text: str, default: float = 0.5) -> float:
    if not text:
        return default
    m = _FLOAT_PATTERN.search(text)
    if not m:
        return default
    try:
        val = float(m.group(0))
        if val < 0:
            return 0.0
        if val > 1:
            return 1.0
        return val
    except Exception:
        return default


def build_llm_reranker(
    bug_db,
    api_base: str,
    model_name: str = "qwen2.5-7b-instruct",
    fusion_weight: float = 0.5,
    topn: int = 50,
    timeout_s: float = 30.0,
    fusion_mode: str = "score",  # "score" | "rank" | "auto"
    gating_threshold: float = 0.15,
    # Optional enhancements (off by default; enable as needed)
    use_bm25_prior: bool = False,
    use_rrf: bool = False,
    diversify_tail: bool = False,
    special_token_boost: bool = False,
    auto_mode: bool = False,
    prompt_style: str = "simple",  # "simple" | "rich"
) -> Callable[[str, List[str], object], List[Tuple[str, float]]]:
    """
    Returns a function to replace `generateRecommendationList`.

    Steps:
      1) Score all candidates with the SABD scorer; take topn into LLM scoring.
      2) Call the local llm_server OpenAI-compatible API for [0, 1] scores.
      3) Fuse: final = (1 - fusion_weight) * sabd + fusion_weight * llm.
      4) Return the full candidate list sorted by final score (non-topn keep SABD scores).
    """

    session = requests.Session()
    llm_cache: Dict[Tuple[str, str], float] = {}
    idf_cache: Dict[str, float] = {}
    doc_len_cache: Dict[str, int] = {}
    avg_doc_len: List[float] = [0.0]  # mutable holder
    chat_url = api_base.rstrip("/") + "/chat/completions"

    def _tokenize(text: str) -> List[str]:
        # Simple tokenization: lowercase + alphanumeric only
        return [t for t in re.split(r"[^a-z0-9]+", (text or "").lower()) if t]

    def _is_special_token(raw: str) -> bool:
        # Exception names, package/class/method, file paths/extensions, hex hashes
        if not raw:
            return False
        if re.search(r"exception$", raw, re.I):
            return True
        if re.search(r"[a-z]+\.[a-z0-9_]+(\.[a-z0-9_]+)+", raw):
            return True
        if re.search(r"\.(java|scala|py|js|xml|conf|log|ini)$", raw):
            return True
        if re.fullmatch(r"[a-f0-9]{7,}", raw):
            return True
        return False

    def _jaccard(a: List[str], b: List[str]) -> float:
        if not a or not b:
            return 0.0
        sa, sb = set(a), set(b)
        inter = len(sa & sb)
        if inter == 0:
            return 0.0
        return inter / float(len(sa | sb))

    def _ensure_idf(bug_db) -> None:
        # Lazy load: build IDF from the full corpus (summary + description)
        if idf_cache:
            return
        df: Dict[str, int] = {}
        total_docs = 0
        total_len = 0
        for bug in bug_db.bugList:
            bid = bug["bug_id"]
            fields = _extract_bug_fields(bug)
            toks = set(_tokenize((fields["summary"] + "\n" + fields["description"]) if fields else ""))
            doc_len = len(toks)
            doc_len_cache[bid] = doc_len
            total_len += doc_len
            if not toks:
                continue
            total_docs += 1
            for t in toks:
                df[t] = df.get(t, 0) + 1
        import math
        for t, c in df.items():
            idf_cache[t] = math.log(1 + (total_docs - c + 0.5) / (c + 0.5)) if c > 0 else 0.0
        avg_doc_len[0] = (total_len / max(1, total_docs)) if total_docs > 0 else 1.0

    def _bm25(anchor_tokens: List[str], cand_tokens: List[str], k1: float = 1.5, b: float = 0.75) -> float:
        if not anchor_tokens or not cand_tokens:
            return 0.0
        # Use anchor tokens as the query terms
        from collections import Counter
        tf_c = Counter(cand_tokens)
        L = len(cand_tokens)
        s = 0.0
        used = set()
        for t in anchor_tokens:
            if t in used:
                continue
            used.add(t)
            tf = tf_c.get(t, 0)
            if tf == 0:
                continue
            idf = idf_cache.get(t, 0.0)
            # Boost salient tokens
            if special_token_boost and _is_special_token(t):
                idf *= 1.5
            denom = tf + k1 * (1 - b + b * (L / max(1e-9, avg_doc_len[0])))
            s += idf * (tf * (k1 + 1) / denom)
        return s

    def recommend(anchor_id: str, candidates: List[str], scorer) -> List[Tuple[str, float]]:
        # 1) Initial SABD ranking
        sabd_scores = scorer.score(anchor_id, candidates)
        base_scores: Dict[str, float] = {c: float(s) for c, s in zip(candidates, sabd_scores)}

        # 1.1 Text/category priors: boost ordering for strong short-text matches
        anchor_bug = scorer.preprocessingList.preprocessors[0].database.getBug(anchor_id)
        a_fields = _extract_bug_fields(anchor_bug)
        a_sum_toks = _tokenize(a_fields["summary"]) if a_fields else []
        a_desc_toks = _tokenize(a_fields["description"]) if a_fields else []
        a_all_toks = a_sum_toks + a_desc_toks

        # If BM25 is enabled, ensure IDF is ready
        if use_bm25_prior:
            _ensure_idf(bug_db)

        adjusted_scores: Dict[str, float] = {}
        bm25_raw: Dict[str, float] = {}
        for cid in candidates:
            cb = scorer.preprocessingList.preprocessors[0].database.getBug(cid)
            b_fields = _extract_bug_fields(cb)
            b_sum_toks = _tokenize(b_fields["summary"]) if b_fields else []
            b_desc_toks = _tokenize(b_fields["description"]) if b_fields else []
            s_j = _jaccard(a_sum_toks, b_sum_toks)  # summary overlap
            d_j = _jaccard(a_desc_toks, b_desc_toks)  # description overlap (weak)
            # BM25 prior (optional)
            if use_bm25_prior:
                bm25_score = _bm25(a_all_toks, b_sum_toks + b_desc_toks)
                bm25_raw[cid] = bm25_score
            prod_bonus = 0.05 if (a_fields["product"] and a_fields["product"] == b_fields["product"]) else 0.0
            comp_bonus = 0.10 if (a_fields["component"] and a_fields["component"] == b_fields["component"]) else 0.0
            prior = 0.30 * s_j + 0.10 * d_j + prod_bonus + comp_bonus
            adjusted_scores[cid] = base_scores[cid] + 0.20 * prior

        # 1.2 Normalize and add BM25 prior
        if use_bm25_prior and bm25_raw:
            vals = list(bm25_raw.values())
            vmin, vmax = min(vals), max(vals)
            if vmax > vmin:
                for cid in candidates:
                    bm25_norm = (bm25_raw[cid] - vmin) / (vmax - vmin)
                    adjusted_scores[cid] += 0.25 * bm25_norm

        # 1.3 Optional: RRF fusion (SABD + BM25) for a more robust pre-ranking
        if use_rrf and use_bm25_prior and bm25_raw:
            pre_sorted = sorted(candidates, key=lambda c: adjusted_scores[c], reverse=True)
            bm_sorted = sorted(candidates, key=lambda c: bm25_raw.get(c, 0.0), reverse=True)
            rank_sabd = {cid: r for r, cid in enumerate(pre_sorted)}
            rank_bm = {cid: r for r, cid in enumerate(bm_sorted)}
            k_rrf = 60
            rrf_score = {cid: (1.0 / (k_rrf + rank_sabd.get(cid, 10**9))) + (1.0 / (k_rrf + rank_bm.get(cid, 10**9))) for cid in candidates}
            vals_adj = [adjusted_scores[c] for c in candidates]
            vmin, vmax = min(vals_adj), max(vals_adj)
            if vmax > vmin:
                adj_norm = {c: (adjusted_scores[c] - vmin) / (vmax - vmin) for c in candidates}
            else:
                adj_norm = {c: 0.5 for c in candidates}
            pre_fused = {c: 0.6 * adj_norm[c] + 0.4 * rrf_score[c] for c in candidates}
        else:
            pre_fused = adjusted_scores

        # 2) Diversify top-N: mostly pre-fused TopM, plus a few same-component/product tail candidates
        base_pool = sorted(candidates, key=lambda c: pre_fused[c], reverse=True)
        if diversify_tail:
            M = max(1, min(topn, int(0.9 * topn)))
            top_main = base_pool[:M]
            a_prod = a_fields.get("product") if a_fields else None
            a_comp = a_fields.get("component") if a_fields else None
            tail_pref = []
            if a_prod or a_comp:
                for cid in base_pool[M:]:
                    cb = scorer.preprocessingList.preprocessors[0].database.getBug(cid)
                    bf = _extract_bug_fields(cb)
                    if (a_prod and bf.get("product") == a_prod) or (a_comp and bf.get("component") == a_comp):
                        tail_pref.append(cid)
                    if len(tail_pref) >= (topn - M):
                        break
            topn_cands = (top_main + tail_pref)[: max(1, min(topn, len(candidates)))]
        else:
            topn_cands = base_pool[: max(1, min(topn, len(candidates)))]

        anchor_bug = bug_db.getBug(anchor_id)
        llm_scores: Dict[str, float] = {}

        for cand_id in topn_cands:
            # Use cache when hit
            cache_key = (anchor_id, cand_id)
            if cache_key in llm_cache:
                llm_scores[cand_id] = llm_cache[cache_key]
                continue

            cand_bug = bug_db.getBug(cand_id)
            if prompt_style == "rich":
                prompt = _build_prompt(anchor_bug, cand_bug)
            else:
                prompt = _build_prompt_simple(anchor_bug, cand_bug)

            payload = {
                "model": model_name,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "max_tokens": 16,
                # Disable sampling entirely for reproducibility
                "temperature": 0.0,
                "top_p": 1.0,
                "n": 1,
            }

            try:
                resp = session.post(chat_url, json=payload, timeout=timeout_s)
                resp.raise_for_status()
                data = resp.json()
                content = data["choices"][0]["message"]["content"]
                score = _extract_float(content, default=None)
            except Exception:
                score = None

            # If parsing failed, keep None to fallback; apply confidence gating around 0.5
            if score is None:
                llm_scores[cand_id] = None
            else:
                dev = abs(score - 0.5)
                if dev < gating_threshold:
                    llm_scores[cand_id] = None
                else:
                    parsed = float(score)
                    llm_scores[cand_id] = parsed
                    llm_cache[cache_key] = parsed
            time.sleep(0.01)  # light rate limiting

        # 3) Fuse within top-N (score/rank modes) and optional auto mode selection
        def _minmax(vals: List[float]) -> List[float]:
            if not vals:
                return vals
            vmin = min(vals)
            vmax = max(vals)
            if vmax <= vmin + 1e-12:
                return [0.5 for _ in vals]
            return [(v - vmin) / (vmax - vmin) for v in vals]

        # Collect valid SABD/LLM scores for top-N
        sabd_top = [adjusted_scores[cid] for cid in topn_cands]
        llm_top_raw = [llm_scores.get(cid, None) for cid in topn_cands]
        llm_parsed = [v for v in llm_top_raw if v is not None]

        # Lower fusion weight dynamically when parse rate is low
        coverage = (len(llm_parsed) / max(1, len(topn_cands)))
        eff_weight = fusion_weight
        if auto_mode:
            if coverage < 0.5:
                eff_weight = min(eff_weight, 0.25)
                local_mode = "rank"
            else:
                local_mode = "score"
        else:
            local_mode = None

        fused_top: Dict[str, float] = {}
        if fusion_mode == "rank" or (auto_mode and local_mode == "rank"):
            # Rank-based fusion (RRF-like), more robust
            # Ranks: higher score -> better rank
            sabd_order = sorted(range(len(topn_cands)), key=lambda i: sabd_top[i], reverse=True)
            sabd_rank = [0] * len(topn_cands)
            for r, i in enumerate(sabd_order):
                sabd_rank[i] = r

            if llm_parsed:
                llm_indices = [i for i, v in enumerate(llm_top_raw) if v is not None]
                llm_vals = [llm_top_raw[i] for i in llm_indices]
                llm_order_local = sorted(range(len(llm_vals)), key=lambda j: llm_vals[j], reverse=True)
                llm_rank_map = {llm_indices[j]: r for r, j in enumerate(llm_order_local)}
            else:
                llm_rank_map = {}

            k_rrf = 60  # smoothing constant
            for i, cid in enumerate(topn_cands):
                r_s = sabd_rank[i]
                rrf_s = 1.0 / (k_rrf + r_s + 1)
                if i in llm_rank_map:
                    r_l = llm_rank_map[i]
                    rrf_l = 1.0 / (k_rrf + r_l + 1)
                    # Upweight more confident LLM outputs
                    fused_top[cid] = (1.0 - eff_weight) * rrf_s + eff_weight * rrf_l
                else:
                    fused_top[cid] = rrf_s
        else:
            # Score-based fusion with min-max
            sabd_top_norm = _minmax(sabd_top)
            if llm_parsed:
                # Min-max on the parsed subset; missing entries stay None
                valid_idxs = [i for i, v in enumerate(llm_top_raw) if v is not None]
                llm_valid = [llm_top_raw[i] for i in valid_idxs]
                llm_valid_norm = _minmax(llm_valid)
                llm_top_norm = [None] * len(topn_cands)
                for idx, nv in zip(valid_idxs, llm_valid_norm):
                    llm_top_norm[idx] = nv
            else:
                llm_top_norm = [None] * len(topn_cands)

            for i, cid in enumerate(topn_cands):
                sabd_n = sabd_top_norm[i]
                llm_n = llm_top_norm[i]
                if llm_n is None:
                    fused_top[cid] = adjusted_scores[cid]
                else:
                    # Adaptive upweight for LLM scores farther from 0.5
                    dev = abs(llm_top_raw[i] - 0.5) if llm_top_raw[i] is not None else 0.0
                    # High summary overlap or same component: relax gate, boost weight
                    reduce_gate = 0.0
                    if a_fields and (a_fields.get("component") or a_fields.get("product")):
                        reduce_gate = 0.05
                    dyn_w = min(0.8, max(0.2, eff_weight * (0.55 + min(0.4, dev + reduce_gate))))
                    fused_top[cid] = (1.0 - dyn_w) * sabd_n + dyn_w * llm_n

        # 4) Final scores: fused within top-N; others keep adjusted SABD scores
        fused: List[Tuple[str, float]] = []
        for cid in candidates:
            if cid in fused_top:
                final = fused_top[cid]
            else:
                final = adjusted_scores[cid]
            fused.append((cid, float(final)))

        # Sort and return
        fused.sort(key=lambda x: x[1], reverse=True)
        return fused

    return recommend


