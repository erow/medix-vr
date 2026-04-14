#!/usr/bin/env python3
"""
Compare QA model outputs from two JSONL files (e.g. eval/results/.../*_eval.jsonl).

Run:
  streamlit run eval/compare_qa.py

Optional (from repo root):
  streamlit run eval/compare_qa.py -- --results-dir /path/to/results

Each JSON line should be a JSON object. Rows are aligned on a join key (default: id).
The question header and answer bodies are read from configurable field names.
Highlights rows where judge scores differ between the two files (same score field path); optional view of only those rows.
Shows aggregate mean scores and matched vs mismatched score strata for the current question filter.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


def _parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare QA JSONL files (used when launched via streamlit).")
    p.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Root directory to scan for *.jsonl (default: <this>/results).",
    )
    return p.parse_args(argv)


def discover_jsonl(root: Path) -> List[Path]:
    if not root.is_dir():
        return []
    out: List[Path] = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if name.endswith(".jsonl"):
                out.append(Path(dirpath) / name)
    return sorted(out)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _get_field(obj: Dict[str, Any], field: str) -> Any:
    if "." not in field:
        return obj.get(field)
    cur: Any = obj
    for part in field.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def _as_join_key(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    return str(value)


def index_by_key(rows: Iterable[Dict[str, Any]], key_field: str) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """Last row wins on duplicate keys; returns (index, duplicate_warnings)."""
    idx: Dict[str, Dict[str, Any]] = {}
    dup: List[str] = []
    for row in rows:
        k = _as_join_key(_get_field(row, key_field))
        if not k:
            continue
        if k in idx:
            dup.append(k)
        idx[k] = row
    return idx, dup


def inner_join_keys(a: Dict[str, Any], b: Dict[str, Any]) -> List[str]:
    return sorted(set(a.keys()) & set(b.keys()))


def filter_keys_by_regex(
    keys: List[str],
    idx_a: Dict[str, Dict[str, Any]],
    question_field: str,
    pattern: Optional[re.Pattern],
) -> List[str]:
    if pattern is None:
        return list(keys)
    out: List[str] = []
    for k in keys:
        row = idx_a.get(k) or {}
        q = _get_field(row, question_field)
        text = "" if q is None else str(q)
        if pattern.search(text):
            out.append(k)
    return out


def format_markdown_block(text: str) -> str:
    if not text:
        return "_empty_"
    return text


def _scores_equal(a: Any, b: Any) -> bool:
    """True if two score values should be treated as the same."""
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if type(a) is type(b) and a == b:
        return True
    try:
        fa, fb = float(a), float(b)
        return abs(fa - fb) < 1e-9
    except (TypeError, ValueError):
        return str(a).strip() == str(b).strip()


def scores_differ(ra: Dict[str, Any], rb: Dict[str, Any], score_field: str) -> bool:
    """True when both rows have comparable scores and they differ, or one score is missing."""
    path = score_field.strip()
    if not path:
        return False
    sa = _get_field(ra, path)
    sb = _get_field(rb, path)
    if sa is None and sb is None:
        return False
    if sa is None or sb is None:
        return True
    return not _scores_equal(sa, sb)


def score_mismatch_keys_in_order(
    keys: List[str],
    idx_a: Dict[str, Dict[str, Any]],
    idx_b: Dict[str, Dict[str, Any]],
    score_field: str,
) -> List[str]:
    return [k for k in keys if scores_differ(idx_a[k], idx_b[k], score_field)]


def _safe_float_score(v: Any) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(str(v).strip())
    except (TypeError, ValueError):
        return None


def _mean(vals: List[float]) -> Optional[float]:
    if not vals:
        return None
    return sum(vals) / len(vals)


def build_score_summary(
    work_keys: List[str],
    idx_a: Dict[str, Dict[str, Any]],
    idx_b: Dict[str, Dict[str, Any]],
    sf: str,
    mismatch_keys: List[str],
) -> Optional[Dict[str, Any]]:
    """Aggregate means over work_keys; stratify by score agreement vs mismatch."""
    path = sf.strip()
    if not path:
        return None

    mismatch_set = set(mismatch_keys)
    vals_a_all: List[float] = []
    vals_b_all: List[float] = []
    vals_matched: List[float] = []
    vals_a_mis: List[float] = []
    vals_b_mis: List[float] = []

    n_matched_both_scored = 0
    n_both_score_missing = 0

    for k in work_keys:
        ra, rb = idx_a[k], idx_b[k]
        sa = _get_field(ra, path)
        sb = _get_field(rb, path)
        fa = _safe_float_score(sa)
        fb = _safe_float_score(sb)
        if fa is not None:
            vals_a_all.append(fa)
        if fb is not None:
            vals_b_all.append(fb)

        if k in mismatch_set:
            if fa is not None:
                vals_a_mis.append(fa)
            if fb is not None:
                vals_b_mis.append(fb)
        else:
            if fa is not None and fb is not None:
                vals_matched.append(fa)
                n_matched_both_scored += 1
            elif fa is None and fb is None:
                n_both_score_missing += 1

    return {
        "n_total": len(work_keys),
        "n_score_mismatch": len(mismatch_keys),
        "n_matched_both_scored": n_matched_both_scored,
        "n_both_score_missing": n_both_score_missing,
        "mean_a": _mean(vals_a_all),
        "mean_b": _mean(vals_b_all),
        "mean_matched": _mean(vals_matched),
        "mean_a_mismatch": _mean(vals_a_mis),
        "mean_b_mismatch": _mean(vals_b_mis),
        "n_rows_scored_a": len(vals_a_all),
        "n_rows_scored_b": len(vals_b_all),
        "n_mismatch_rows_scored_a": len(vals_a_mis),
        "n_mismatch_rows_scored_b": len(vals_b_mis),
    }


def _format_mean(m: Optional[float]) -> str:
    if m is None:
        return "—"
    if abs(m - round(m)) < 1e-9:
        return str(int(round(m)))
    return f"{m:.4f}".rstrip("0").rstrip(".")


def _format_score(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return f"{value:.4g}".rstrip("0").rstrip(".")
    return str(value)


def main() -> None:
    try:
        import streamlit as st
    except ImportError as e:
        print(
            "Streamlit is required. Install with:\n"
            "  pip install streamlit\n"
            "Then run:\n"
            "  streamlit run eval/compare_qa.py",
            file=sys.stderr,
        )
        raise SystemExit(1) from e

    argv = list(sys.argv[1:])
    if argv and argv[0] == "--":
        argv = argv[1:]
    args = _parse_args(argv)

    here = Path(__file__).resolve().parent
    default_root = here / "results"
    results_dir = args.results_dir or default_root

    st.set_page_config(page_title="QA compare", layout="wide")
    st.title("Compare QA (JSONL)")

    with st.sidebar:
        st.header("Paths")
        root_input = st.text_input("Results root", value=str(results_dir))
        root = Path(root_input).expanduser()
        files = discover_jsonl(root)
        if not files:
            st.warning(f"No .jsonl under {root}")

        def _rel(p: Path) -> str:
            try:
                return str(p.relative_to(root))
            except ValueError:
                return str(p)

        rels = [_rel(p) for p in files]

        def _pick(label: str, key: str) -> Optional[Path]:
            if not files:
                return None
            i = st.selectbox(label, range(len(files)), format_func=lambda i: rels[i], key=key)
            return files[i]

        path_a = _pick("File A (model 1)", "fa")
        path_b = _pick("File B (model 2)", "fb")

        st.header("Fields")
        join_key = st.text_input("Join key (same value = same question row)", value="id")
        ground_truth_field = st.text_input("Ground truth field", value="answer")
        question_field = st.text_input("Question field (header)", value="question")
        col_a = st.text_input("Answer field — file A", value="response")
        col_b = st.text_input("Answer field — file B", value="response")
        score_field = st.text_input(
            "Score field (for display & score mismatch; dot path, e.g. evaluation.score)",
            value="evaluation.score",
        )

        st.header("Filter")
        regex_raw = st.text_input("Regex on question (empty = no filter)", value="")
        try:
            pattern = re.compile(regex_raw) if regex_raw.strip() else None
        except re.error as err:
            st.error(f"Invalid regex: {err}")
            pattern = None

        st.header("Discrepancy")
        only_differ = st.checkbox(
            "Only rows where A/B scores differ (same join key, same score field)",
            value=False,
        )

    if not files or path_a is None or path_b is None:
        st.stop()

    rows_a = load_jsonl(path_a)
    rows_b = load_jsonl(path_b)
    idx_a, dup_a = index_by_key(rows_a, join_key)
    idx_b, dup_b = index_by_key(rows_b, join_key)

    if dup_a:
        st.caption(f"File A: {len(set(dup_a))} duplicate join keys (last row kept).")
    if dup_b:
        st.caption(f"File B: {len(set(dup_b))} duplicate join keys (last row kept).")

    keys = inner_join_keys(idx_a, idx_b)
    if not keys:
        st.error("No overlapping join keys between the two files. Check the join key field name.")
        st.stop()

    keys_f = filter_keys_by_regex(keys, idx_a, question_field, pattern)
    if pattern is not None and not keys_f:
        st.warning("Regex matches no rows (among keys present in both files).")
        st.stop()

    work_keys = keys_f if pattern is not None else keys

    sf = score_field.strip()
    mismatches = score_mismatch_keys_in_order(work_keys, idx_a, idx_b, sf) if sf else []
    mismatch_set: Set[str] = set(mismatches)
    nav_keys = mismatches if only_differ else work_keys

    summary = build_score_summary(work_keys, idx_a, idx_b, sf, mismatches) if sf else None
    if summary is not None:
        st.subheader("Summary (current question filter)")
        m_a, m_b = summary["mean_a"], summary["mean_b"]
        st.caption(
            "Mean score = average of numeric judge scores in the filtered set "
            "(for binary 0/1 this matches accuracy). "
            "**Matched stratum** = both files have a score and the scores agree. "
            "**Mismatched** = scores differ or exactly one side is missing. "
            f"Rows with numeric score: A **{summary['n_rows_scored_a']}**, B **{summary['n_rows_scored_b']}** "
            f"(of **{summary['n_total']}** filtered)."
        )
        r1 = st.columns(4)
        r1[0].metric("Mean score · A", _format_mean(m_a))
        r1[1].metric("Mean score · B", _format_mean(m_b))
        r1[2].metric("Score-mismatched questions", str(summary["n_score_mismatch"]))
        r1[3].metric("Score-matched (both scored)", str(summary["n_matched_both_scored"]))
        r2 = st.columns(4)
        r2[0].metric("Mean score · matched stratum", _format_mean(summary["mean_matched"]))
        r2[1].metric(
            "Mean score · A (mismatch only)",
            _format_mean(summary["mean_a_mismatch"]),
        )
        r2[2].metric(
            "Mean score · B (mismatch only)",
            _format_mean(summary["mean_b_mismatch"]),
        )
        r2[3].metric("Both scores missing", str(summary["n_both_score_missing"]))
        st.caption(
            f"Mismatched rows with a numeric score: A **{summary['n_mismatch_rows_scored_a']}**, "
            f"B **{summary['n_mismatch_rows_scored_b']}** "
            "(means are over those subsets only)."
        )
        st.divider()
    elif work_keys:
        st.info("Set a **Score field** in the sidebar to see mean scores and mismatch breakdown.")

    if only_differ and not nav_keys:
        hint = (
            "Set a score field path above, or uncheck “Only rows where A/B scores differ”, or adjust the regex."
            if not sf
            else "No score mismatches in the current question filter. Uncheck the filter or adjust the regex."
        )
        st.warning(hint)
        st.stop()

    if "qa_row" not in st.session_state:
        st.session_state.qa_row = 0

    sig = (str(path_a), str(path_b), join_key, regex_raw, sf, only_differ, len(nav_keys))
    if st.session_state.get("_qa_sig") != sig:
        st.session_state._qa_sig = sig
        st.session_state.qa_row = 0

    mx = max(0, len(nav_keys) - 1)
    st.session_state.qa_row = max(0, min(mx, int(st.session_state.qa_row)))

    st.caption(
        f"**A:** `{path_a.name}` · **B:** `{path_b.name}` · "
        f"{len(nav_keys)} row(s) in view · {len(mismatches)} score mismatch(es) / "
        f"{len(work_keys)} after question filter · {len(keys)} aligned keys"
    )

    c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
    with c1:
        prev = st.button("← Prev", disabled=st.session_state.qa_row <= 0)
    with c2:
        nxt = st.button("Next →", disabled=st.session_state.qa_row >= mx)
    with c3:
        jump_next = st.button("↓ Next score mismatch", disabled=len(mismatch_set) == 0)
    with c4:
        jump_prev = st.button("↑ Prev score mismatch", disabled=len(mismatch_set) == 0)
    if prev:
        st.session_state.qa_row = max(0, st.session_state.qa_row - 1)
    if nxt:
        st.session_state.qa_row = min(mx, st.session_state.qa_row + 1)

    idx_cur = int(st.session_state.qa_row)
    if jump_next and mismatch_set:
        nxt_i = None
        for j in range(idx_cur + 1, len(nav_keys)):
            if nav_keys[j] in mismatch_set:
                nxt_i = j
                break
        if nxt_i is None:
            for j in range(0, idx_cur):
                if nav_keys[j] in mismatch_set:
                    nxt_i = j
                    break
        if nxt_i is not None:
            st.session_state.qa_row = nxt_i
    if jump_prev and mismatch_set:
        prv_i = None
        for j in range(idx_cur - 1, -1, -1):
            if nav_keys[j] in mismatch_set:
                prv_i = j
                break
        if prv_i is None:
            for j in range(len(nav_keys) - 1, idx_cur, -1):
                if nav_keys[j] in mismatch_set:
                    prv_i = j
                    break
        if prv_i is not None:
            st.session_state.qa_row = prv_i

    st.session_state.qa_row = max(0, min(mx, int(st.session_state.qa_row)))

    idx_pos = int(
        st.number_input(
            "Row index (0-based, filtered list)",
            min_value=0,
            max_value=mx,
            step=1,
            key="qa_row",
        )
    )

    key = nav_keys[int(idx_pos)]
    ra, rb = idx_a[key], idx_b[key]
    q = _get_field(ra, question_field)
    if q is None:
        q = _get_field(rb, question_field)
    q_str = "" if q is None else str(q)

    gt = _get_field(ra, ground_truth_field)
    if gt is None:
        gt = _get_field(rb, ground_truth_field)
    gt_str = "" if gt is None else str(gt)

    st.markdown("### Ground truth")
    st.markdown(format_markdown_block(gt_str) if gt_str else "_missing ground truth field_")

    st.markdown("### Question")
    st.markdown(q_str if q_str else "_missing question field_")

    score_differs = scores_differ(ra, rb, sf) if sf else False
    if not sf:
        st.caption("Set **Score field** in the sidebar to enable score mismatch highlighting and filters.")
    elif score_differs:
        sc_a = _get_field(ra, sf)
        sc_b = _get_field(rb, sf)
        st.info(
            f"**Score discrepancy:** `{sf}` differs between files "
            f"(A: {_format_score(sc_a) if sc_a is not None else '—'} · "
            f"B: {_format_score(sc_b) if sc_b is not None else '—'})."
        )
    else:
        st.caption(f"Scores match for `{sf}` (numeric tolerance for floats).")

    st.divider()

    if sf:
        sc_a = _get_field(ra, sf)
        sc_b = _get_field(rb, sf)
        score_parts: List[str] = []
        if sc_a is not None:
            score_parts.append(f"A: {_format_score(sc_a)}")
        if sc_b is not None:
            score_parts.append(f"B: {_format_score(sc_b)}")
        if score_parts:
            st.markdown("**Score** · " + " · ".join(score_parts))

    va = _get_field(ra, col_a)
    vb = _get_field(rb, col_b)
    sa = format_markdown_block("" if va is None else str(va))
    sb = format_markdown_block("" if vb is None else str(vb))

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(f"#### A — `{col_a}`")
        st.markdown(sa)
    with right:
        st.markdown(f"#### B — `{col_b}`")
        st.markdown(sb)

    with st.expander("Raw JSON (aligned row)"):
        st.json({"join_key": key, "row_a": ra, "row_b": rb})


if __name__ == "__main__":
    main()
