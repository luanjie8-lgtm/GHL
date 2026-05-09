#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build graph inputs for SABD (Report/Component nodes + edges) with minimal assumptions.

Outputs (saved under --out_dir):
  - report_id_map.json          { report_id(str): idx(int) }
  - component_id_map.json       { component(str): idx(int) }
  - edges.npy                   int64 array of shape [E, 3]  (src, dst, edge_type)
                                edge_type: 0=Report-Component, 1=Report-Report
  - node_features.npy           float32 array of shape [N_report, D]  (TF-IDF for reports only)

Conventions:
  - Report ID key priority: bug_id > id > issue_id > report_id
  - Component key priority: component > subsystem > module > product
  - Text fields used for TF-IDF: short_desc + description (if present)

Usage example:
  python util/graph_build.py \
      --bug_json /path/to/spark_soft_clean.json \
      --train_ids /path/to/training_spark.txt \
      --val_ids /path/to/validation_spark.txt \
      --test_ids /path/to/test_spark.txt \
      --out_dir /path/to/graph_out \
      --topn 10

Advanced field control:
  python util/graph_build.py \
      --bug_json /path/to/dataset.json \
      --out_dir /path/to/graph_out \
      --max_text_fields 10 \
      --max_component_fields 8 \
      --max_version_fields 6 \
      --field_filter "bug,issue,error"

Notes:
  - Input JSON can be either an array of objects or a dict with a list under a common key.
  - ID lists are optional; if provided, we restrict report_id_map to their union.
  - Field limits: text (8), component (6), version (5) by default, customizable via arguments.
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Tuple, Set

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Default field keys with fallback options
REPORT_ID_KEYS = ["bug_id", "id", "issue_id", "report_id", "bugid", "issueid"]
COMPONENT_KEYS = ["component", "subsystem", "module", "product", "category", "area", "subsystem"]
VERSION_KEYS = ["version", "ver", "release", "build", "version_number"]
TEXT_KEYS = ["short_desc", "summary", "description", "desc", "title", "content", "text", "message"]

def auto_detect_fields(records: List[Dict[str, Any]], max_text_fields: int = 8, max_component_fields: int = 6, max_version_fields: int = 5, max_fields_per_type: int = 5) -> Dict[str, List[str]]:
    """
    Automatically detect available fields in the dataset
    """
    if not records:
        return {
            "report_id_keys": REPORT_ID_KEYS,
            "component_keys": COMPONENT_KEYS,
            "version_keys": VERSION_KEYS,
            "text_keys": TEXT_KEYS
        }
    
    # Get all unique keys from the first few records
    sample_size = min(10, len(records))
    all_keys = set()
    for i in range(sample_size):
        all_keys.update(records[i].keys())
    
    # Auto-detect fields based on common patterns with priority scoring
    detected_fields = {
        "report_id_keys": [],
        "component_keys": [],
        "version_keys": [],
        "text_keys": []
    }
    
    # Priority patterns for each field type (higher priority first)
    priority_patterns = {
        "report_id_keys": [
            ("bug_id", 100), ("id", 90), ("issue_id", 85), ("report_id", 80),
            ("bugid", 75), ("issueid", 70), ("ticket_id", 65), ("case_id", 60)
        ],
        "component_keys": [
            ("component", 100), ("category", 95), ("module", 90), ("area", 85),
            ("subsystem", 80), ("product", 75), ("section", 70), ("group", 65)
        ],
        "version_keys": [
            ("version", 100), ("ver", 95), ("release", 90), ("build", 85),
            ("version_number", 80), ("release_version", 75), ("build_number", 70)
        ],
        "text_keys": [
            ("short_desc", 100), ("summary", 95), ("description", 90), ("title", 85),
            ("content", 80), ("text", 75), ("message", 70), ("desc", 65)
        ]
    }
    
    # Exclusion patterns to avoid misclassification
    exclusion_patterns = {
        "report_id_keys": ["dup_id", "duplicate_id"],  # exclude duplicate-ID-like fields
        "version_keys": ["severity", "priority", "status"]  # exclude non-version fields
    }
    
    # Score each field based on priority patterns
    field_scores = {}
    for key in all_keys:
        key_lower = key.lower()
        field_scores[key] = {"report_id": 0, "component": 0, "version": 0, "text": 0}
        
        for field_type, patterns in priority_patterns.items():
            # Check exclusion list
            excluded = False
            if field_type in exclusion_patterns:
                for exclude_pattern in exclusion_patterns[field_type]:
                    if exclude_pattern in key_lower:
                        excluded = True
                        break
            
            if not excluded:
                for pattern, score in patterns:
                    # Stricter match: full key or word-boundary-like substring
                    if (pattern == key_lower or  # exact match
                        (pattern in key_lower and 
                         (key_lower.startswith(pattern) or 
                          key_lower.endswith(pattern) or
                          f"_{pattern}_" in f"_{key_lower}_"))):  # boundary-like match
                        field_scores[key][field_type.replace("_keys", "")] = score
                        break
    
    # Select best fields for each type (limit to top 3 per type)
    for field_type in detected_fields:
        type_name = field_type.replace("_keys", "")
        # Sort fields by score for this type
        sorted_fields = sorted(
            [(key, field_scores[key][type_name]) for key in all_keys],
            key=lambda x: x[1],
            reverse=True
        )
        # Take top N fields with score > 0 (configurable)
        # Different limits for different field types
        if field_type == "text_keys":
            max_fields = max_text_fields  # More text fields for better coverage
        elif field_type == "component_keys":
            max_fields = max_component_fields  # More component fields for better categorization
        elif field_type == "version_keys":
            max_fields = max_version_fields  # Version fields
        else:
            max_fields = max_fields_per_type  # Default for report_id
        
        detected_fields[field_type] = [
            field for field, score in sorted_fields[:max_fields] 
            if score > 0
        ]
    
    # Fallback to default keys if no fields detected
    for field_type in detected_fields:
        if not detected_fields[field_type]:
            if field_type == "report_id_keys":
                detected_fields[field_type] = REPORT_ID_KEYS
            elif field_type == "component_keys":
                detected_fields[field_type] = COMPONENT_KEYS
            elif field_type == "version_keys":
                detected_fields[field_type] = VERSION_KEYS
            elif field_type == "text_keys":
                detected_fields[field_type] = TEXT_KEYS
    
    return detected_fields


def read_json_records(path: str) -> List[Dict[str, Any]]:
    """Read bug database. Supports JSON array/object or JSON Lines (NDJSON)."""
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    # Try standard JSON first
    try:
        data = json.loads(content)
        if isinstance(data, list):
            return data
        for k in ["records", "data", "bugs", "items", "reports"]:
            if isinstance(data, dict) and k in data and isinstance(data[k], list):
                return data[k]
        return [data] if isinstance(data, dict) else []
    except json.JSONDecodeError:
        # Try JSON Lines (each line is a JSON object)
        records: List[Dict[str, Any]] = []
        for ln in content.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    records.append(obj)
            except json.JSONDecodeError:
                # skip malformed lines silently
                continue
        return records


def extract_first(record: Dict[str, Any], keys: List[str], default: Any = None) -> Any:
    for k in keys:
        if k in record and record[k] not in (None, ""):
            return record[k]
    return default


def load_id_list(path: str) -> Set[str]:
    if not path:
        return set()
    s = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            t = line.strip()
            if t:
                s.add(t)
    return s


def normalize_component(val: Any) -> str:
    if val is None:
        return "<UNK_COMPONENT>"
    return str(val).strip().lower() or "<UNK_COMPONENT>"


def normalize_version(val: Any) -> str:
    if val is None:
        return "<UNK_VERSION>"
    return str(val).strip() or "<UNK_VERSION>"


def build_corpus_text(rec: Dict[str, Any], text_keys: List[str] = None) -> str:
    if text_keys is None:
        text_keys = TEXT_KEYS
    
    parts: List[str] = []
    for k in text_keys:
        v = rec.get(k)
        if isinstance(v, str) and v.strip():
            parts.append(v.strip())
    
    # Combine text parts
    combined_text = " \n ".join(parts) if parts else ""
    
    # Apply enhanced text preprocessing
    try:
        from enhanced_text_preprocessor import enhanced_clean_text
        cleaned_text = enhanced_clean_text(
            combined_text,
            use_stopwords=True,
            use_stemming=False,
            use_lemmatization=True,
            clean_code_patterns=True,
            remove_numbers=False,
            remove_punctuation=False
        )
        return cleaned_text
    except ImportError:
        # Fallback to original text if preprocessor not available
        return combined_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bug_json", required=True, help="Path to bug database json (cleaned)")
    ap.add_argument("--train_ids", default=None, help="Optional train ids txt (one id per line)")
    ap.add_argument("--val_ids", default=None, help="Optional val ids txt")
    ap.add_argument("--test_ids", default=None, help="Optional test ids txt")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--topn", type=int, default=10, help="TopN TF-IDF neighbors for Report–Report edges")
    ap.add_argument("--report_id_field", help="Custom report ID field name")
    ap.add_argument("--component_field", help="Custom component field name")
    ap.add_argument("--version_field", help="Custom version field name")
    ap.add_argument("--text_fields", help="Custom text fields (comma-separated)")
    ap.add_argument("--max_fields_per_type", type=int, default=8, help="Maximum fields per type (default: 8 for text, 6 for component, 5 for others)")
    ap.add_argument("--max_text_fields", type=int, default=8, help="Maximum text fields (default: 8)")
    ap.add_argument("--max_component_fields", type=int, default=6, help="Maximum component fields (default: 6)")
    ap.add_argument("--max_version_fields", type=int, default=5, help="Maximum version fields (default: 5)")
    ap.add_argument("--field_filter", help="Only use fields containing these patterns (comma-separated)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    records = read_json_records(args.bug_json)
    if not records:
        print("[ERROR] No records found in", args.bug_json, file=sys.stderr)
        sys.exit(1)
    
    # Auto-detect fields in the dataset
    print("[INFO] Auto-detecting fields in the dataset...")
    detected_fields = auto_detect_fields(
        records,
        max_text_fields=getattr(args, 'max_text_fields', 8),
        max_component_fields=getattr(args, 'max_component_fields', 6),
        max_version_fields=getattr(args, 'max_version_fields', 5),
        max_fields_per_type=getattr(args, 'max_fields_per_type', 5)
    )
    
    # Use detected fields or fallback to defaults
    report_id_keys = detected_fields["report_id_keys"]
    component_keys = detected_fields["component_keys"]
    version_keys = detected_fields["version_keys"]
    text_keys = detected_fields["text_keys"]
    
    print(f"[INFO] Detected fields:")
    print(f"  Report ID: {report_id_keys}")
    print(f"  Component: {component_keys}")
    print(f"  Version: {version_keys}")
    print(f"  Text: {text_keys}")
    
    # Warn if too many fields detected
    total_fields = len(report_id_keys) + len(component_keys) + len(version_keys) + len(text_keys)
    if total_fields > 20:
        print(f"[WARNING] Detected {total_fields} fields, which may slow down processing")
        print(f"[WARNING] Consider using --text_fields to specify only essential text fields")
    
    # Show field selection strategy
    print(f"[INFO] Field selection strategy:")
    print(f"  - Limited to top 3 fields per type based on priority scoring")
    print(f"  - Use command line arguments to override if needed")
    
    # Override with command line arguments if provided
    if args.report_id_field:
        report_id_keys = [args.report_id_field]
    if args.component_field:
        component_keys = [args.component_field]
    if args.version_field:
        version_keys = [args.version_field]
    if args.text_fields:
        text_keys = args.text_fields.split(',')
    
    # Apply field filtering if specified
    if args.field_filter:
        filter_patterns = args.field_filter.split(',')
        print(f"[INFO] Applying field filter: {filter_patterns}")
        
        def should_keep_field(field_name):
            return any(pattern.lower() in field_name.lower() for pattern in filter_patterns)
        
        report_id_keys = [f for f in report_id_keys if should_keep_field(f)]
        component_keys = [f for f in component_keys if should_keep_field(f)]
        version_keys = [f for f in version_keys if should_keep_field(f)]
        text_keys = [f for f in text_keys if should_keep_field(f)]
        
        print(f"[INFO] After filtering:")
        print(f"  Report ID: {report_id_keys}")
        print(f"  Component: {component_keys}")
        print(f"  Version: {version_keys}")
        print(f"  Text: {text_keys}")

    # Optional filter set
    keep_ids: Set[str] = set()
    for p in [args.train_ids, args.val_ids, args.test_ids]:
        keep_ids |= load_id_list(p)

    # Pass 1: collect report ids, component names, version names, and text
    print(f"[INFO] Processing {len(records)} records...")
    report_ids: List[str] = []
    components: List[str] = []
    versions: List[str] = []
    texts: List[str] = []

    processed_count = 0
    for i, rec in enumerate(records):
        # Show progress every 1000 records
        if i % 1000 == 0 and i > 0:
            print(f"[PROGRESS] Processed {i}/{len(records)} records ({i/len(records)*100:.1f}%)")
        
        rid_raw = extract_first(rec, report_id_keys)
        if rid_raw is None:
            continue
        rid = str(rid_raw)
        if keep_ids and rid not in keep_ids:
            continue
        comp = normalize_component(extract_first(rec, component_keys, None))
        version = normalize_version(extract_first(rec, version_keys, None))
        txt = build_corpus_text(rec, text_keys)

        report_ids.append(rid)
        components.append(comp)
        versions.append(version)
        texts.append(txt)
        processed_count += 1
    
    print(f"[INFO] Successfully processed {processed_count} records")

    # If filtering removed all, fallback to all records (no filter)
    if not report_ids:
        print("[INFO] No records passed filter, using all records...")
        for rec in records:
            rid_raw = extract_first(rec, REPORT_ID_KEYS)
            if rid_raw is None:
                continue
            rid = str(rid_raw)
            comp = normalize_component(extract_first(rec, COMPONENT_KEYS, None))
            version = normalize_version(extract_first(rec, VERSION_KEYS, None))
            txt = build_corpus_text(rec)
            report_ids.append(rid)
            components.append(comp)
            versions.append(version)
            texts.append(txt)

    # Stable mapping by sorted keys
    unique_reports = sorted(set(report_ids))
    unique_components = sorted(set(components))
    unique_versions = sorted(set(versions))

    report_id_map: Dict[str, int] = {rid: i for i, rid in enumerate(unique_reports)}
    component_id_map: Dict[str, int] = {c: i for i, c in enumerate(unique_components)}
    version_id_map: Dict[str, int] = {v: i for i, v in enumerate(unique_versions)}

    # Save maps
    with open(os.path.join(args.out_dir, "report_id_map.json"), "w", encoding="utf-8") as f:
        json.dump(report_id_map, f, ensure_ascii=False)
    with open(os.path.join(args.out_dir, "component_id_map.json"), "w", encoding="utf-8") as f:
        json.dump(component_id_map, f, ensure_ascii=False)
    with open(os.path.join(args.out_dir, "version_id_map.json"), "w", encoding="utf-8") as f:
        json.dump(version_id_map, f, ensure_ascii=False)

    # Build TF-IDF for reports (aligned to unique_reports order)
    print(f"[INFO] Building TF-IDF features for {len(unique_reports)} unique reports...")
    rid_to_text: Dict[str, str] = {}
    rid_to_comp: Dict[str, str] = {}
    # Pick first occurrence per report_id (already dedup by unique_reports later)
    for rid, comp, txt in zip(report_ids, components, texts):
        if rid not in rid_to_text:
            rid_to_text[rid] = txt or ""
        if rid not in rid_to_comp:
            rid_to_comp[rid] = comp or "<unk_component>"
    corpus: List[str] = []
    empty_cnt = 0
    for rid in unique_reports:
        txt = (rid_to_text.get(rid) or "").strip()
        if not txt:
            # Fallback: use component or id as tokens to avoid empty vocabulary
            comp = rid_to_comp.get(rid, "<unk_component>")
            txt = f"{comp} {rid}"
            empty_cnt += 1
        corpus.append(txt)

    if empty_cnt == len(corpus):
        print("[WARN] All texts were empty. Falling back to report ids only.", file=sys.stderr)

    print(f"[INFO] Computing TF-IDF features...")
    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\\b\\w+\\b",
        lowercase=True,
        stop_words=None,
        min_df=1,
    )
    try:
        X = vectorizer.fit_transform(corpus)  # [N_report, D]
        print(f"[INFO] TF-IDF computed successfully: {X.shape}")
    except ValueError:
        # Fallback: hashing on char-ngrams to guarantee non-empty features
        print(f"[INFO] Using fallback HashingVectorizer...")
        from sklearn.feature_extraction.text import HashingVectorizer
        hv = HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=2048, alternate_sign=False)
        X = hv.transform(corpus)
        print(f"[INFO] HashingVectorizer computed successfully: {X.shape}")

    # Save node features for reports only
    node_features = X.astype(np.float32)
    # Convert to dense safely if small; keep sparse otherwise
    try:
        node_features = node_features.toarray().astype(np.float32)
    except Exception:
        # Fall back to dense conversion via .A
        node_features = node_features.A.astype(np.float32)
    np.save(os.path.join(args.out_dir, "node_features.npy"), node_features)

    # Edges: Report–Component
    rc_edges: List[Tuple[int, int, int]] = []
    for rid, comp in zip(report_ids, components):
        if rid in report_id_map and comp in component_id_map:
            src = report_id_map[rid]
            dst = component_id_map[comp]
            # For hetero graph we still store an edge; consumer should know dst belongs to component space.
            rc_edges.append((src, dst, 0))

    # Edges: Report–Version
    rv_edges: List[Tuple[int, int, int]] = []
    for rid, version in zip(report_ids, versions):
        if rid in report_id_map and version in version_id_map:
            src = report_id_map[rid]
            dst = version_id_map[version]
            # For hetero graph we still store an edge; consumer should know dst belongs to version space.
            rv_edges.append((src, dst, 2))

    # Edges: Report–Report TopN by TF-IDF cosine
    print(f"[INFO] Computing Report-Report similarity edges (TopN={args.topn})...")
    # Compute on dense matrix in chunks to save memory
    rr_edges: List[Tuple[int, int, int]] = []
    N = len(unique_reports)
    B = 2048  # chunk size
    total_chunks = (N + B - 1) // B
    for chunk_idx, i in enumerate(range(0, N, B)):
        j = min(i + B, N)
        if chunk_idx % 10 == 0 or chunk_idx == total_chunks - 1:
            print(f"[PROGRESS] Computing similarity chunk {chunk_idx+1}/{total_chunks} ({chunk_idx+1}/{total_chunks*100:.1f}%)")
        
        sim = cosine_similarity(node_features[i:j], node_features)  # [b, N]
        # Zero self-sim
        for r in range(j - i):
            sim[r, i + r] = -1.0
        topn = min(args.topn, N - 1)
        idx = np.argpartition(sim, -topn, axis=1)[:, -topn:]
        # Gather exact scores and sort
        for r in range(j - i):
            candidates = idx[r]
            scores = sim[r, candidates]
            order = np.argsort(-scores)
            for k in order:
                rr_edges.append((i + r, int(candidates[k]), 1))

    # Stack and save edges
    print(f"[INFO] Saving graph data...")
    print(f"[INFO] Edge counts: Report-Component={len(rc_edges)}, Report-Version={len(rv_edges)}, Report-Report={len(rr_edges)}")
    edges = np.asarray(rc_edges + rv_edges + rr_edges, dtype=np.int64)
    np.save(os.path.join(args.out_dir, "edges.npy"), edges)

    print(f"Saved: {args.out_dir}")
    print(f"  report_id_map.json: {len(report_id_map)} reports")
    print(f"  component_id_map.json: {len(component_id_map)} components")
    print(f"  version_id_map.json: {len(version_id_map)} versions")
    print(f"  node_features.npy: {node_features.shape}")
    print(f"  edges.npy: {edges.shape}")
    
    # Print field detection summary
    print(f"\nField Detection Summary:")
    print(f"  Text fields used: {len(detected_fields['text_keys'])} (max: {getattr(args, 'max_text_fields', 8)})")
    print(f"  Component fields used: {len(detected_fields['component_keys'])} (max: {getattr(args, 'max_component_fields', 6)})")
    print(f"  Version fields used: {len(detected_fields['version_keys'])} (max: {getattr(args, 'max_version_fields', 5)})")
    if len(detected_fields['text_keys']) > 0:
        print(f"  Text fields: {', '.join(detected_fields['text_keys'])}")
    if len(detected_fields['component_keys']) > 0:
        print(f"  Component fields: {', '.join(detected_fields['component_keys'])}")
    if len(detected_fields['version_keys']) > 0:
        print(f"  Version fields: {', '.join(detected_fields['version_keys'])}")


if __name__ == "__main__":
    main()


