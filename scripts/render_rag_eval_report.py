"""Render the latest retrieval evaluation run as a static HTML page for review.

Each case shows its question, expected answer points and plan next to the gold
evidence and the chunks retrieval actually surfaced, so a reviewer can judge
whether a miss is a retrieval failure or better evidence than the gold.
"""

# ruff: noqa: T201

from __future__ import annotations

import argparse
import html
import json
import sqlite3
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG_PATH = REPOSITORY_ROOT / "logs" / "rag_retrieval_eval.log"
DEFAULT_FIXTURE_PATH = REPOSITORY_ROOT / "scripts" / "rag_retrieval_cases.json"
DEFAULT_DATABASE_PATH = REPOSITORY_ROOT / "data" / "new4.db"
DEFAULT_OUTPUT_PATH = REPOSITORY_ROOT / "logs" / "rag_retrieval_eval.html"

Record = dict[str, Any]


def latest_records(lines: Iterable[str]) -> list[Record]:
    """Keep the most recent log record for each case, in first-seen order."""
    records: dict[str, Record] = {}
    for line in lines:
        if not line.strip():
            continue
        record = json.loads(line)
        records.pop(record["case_id"], None)
        records[record["case_id"]] = record
    return list(records.values())


def chunk_summary(metadata: str | None) -> Record:
    """Read speaker, date, house and debate from a chunk's stored metadata."""
    if not metadata:
        return {}
    try:
        doc = json.loads(metadata).get("doc_metadata", {})
    except (json.JSONDecodeError, AttributeError):
        return {}
    talker = doc.get("talker") or {}
    return {
        "speaker": talker.get("name"),
        "party": talker.get("party"),
        "date": doc.get("sitting_date"),
        "house": doc.get("house"),
        "debate": " / ".join(doc.get("debate_titles") or []),
    }


def load_chunks(database_path: Path | None, chunk_ids: set[str]) -> dict[str, Record]:
    """Fetch text and metadata for chunks that retrieval did not surface."""
    if database_path is None or not chunk_ids or not database_path.is_file():
        return {}
    uri = f"file:{database_path}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        placeholders = ",".join("?" * len(chunk_ids))
        rows = connection.execute(
            "SELECT chunk_id, chunk_text, source_document_id, metadata "  # noqa: S608
            f"FROM document_chunks WHERE chunk_id IN ({placeholders})",
            sorted(chunk_ids),
        ).fetchall()
    return {
        chunk_id: {
            "chunk_id": chunk_id,
            "chunk_text": text,
            "source_document_id": source_document_id,
            "metadata": metadata,
        }
        for chunk_id, text, source_document_id, metadata in rows
    }


def _e(value: object) -> str:
    return html.escape("" if value is None else str(value))


def _chunk_html(
    chunk: Mapping[str, Any] | None,
    *,
    chunk_id: str,
    badges: list[tuple[str, str]],
    css_class: str = "",
) -> str:
    badge_html = "".join(f'<span class="badge {cls}">{_e(text)}</span>' for cls, text in badges)
    if chunk is None:
        return (
            f'<div class="chunk missing {css_class}"><div class="head">{badge_html}'
            f"<code>{_e(chunk_id)}</code></div>"
            '<p class="muted">Text unavailable: chunk is not in the log or database.</p></div>'
        )
    info = chunk_summary(chunk.get("metadata"))
    meta = " · ".join(
        _e(part)
        for part in (
            info.get("speaker"),
            info.get("party"),
            info.get("house"),
            info.get("date"),
        )
        if part
    )
    text = chunk.get("chunk_text") or ""
    return (
        f'<div class="chunk {css_class}" data-chunk="{_e(chunk_id)}">'
        f'<div class="head">{badge_html}<code>{_e(chunk_id)}</code>'
        f'<span class="meta">{meta}</span></div>'
        f'<div class="debate">{_e(info.get("debate"))}</div>'
        f'<details><summary><span class="preview">{_e(text[:280])}'
        f"{'…' if len(text) > 280 else ''}</span>"
        '<span class="less">Collapse</span></summary>'
        f'<div class="full">{_e(text)}</div></details></div>'
    )


def _plan_html(expected: Mapping[str, Any] | None, applied: Mapping[str, Any] | None) -> str:
    def block(title: str, value: Mapping[str, Any] | None) -> str:
        body = json.dumps(value, indent=1, ensure_ascii=False) if value else "—"
        return f"<div><h4>{title}</h4><pre>{_e(body)}</pre></div>"

    plans = block("Expected plan", expected) + block("Applied plan", applied)
    return f'<div class="plans">{plans}</div>'


def footprint_text(footprint: Mapping[str, Any] | None) -> str:
    """Describe one case's energy and water, or nothing for logs written before tracking."""
    if not footprint:
        return ""
    energy = footprint["energy_wh"]
    water = footprint["water_ml"]
    return (
        f"{energy['central']:.3f} Wh ({energy['low']:.3f}-{energy['high']:.3f}), "
        f"{water['central']:.2f} mL water"
    )


def _footprint_html(footprint: Mapping[str, Any] | None) -> str:
    """Render a case's footprint with its per-stage split."""
    if not footprint:
        return ""
    rows = "".join(
        f"<tr><td>{_e(stage['stage'])}</td><td>{stage['calls']}</td>"
        f"<td>{stage['input_tokens']:,}</td><td>{stage['output_tokens']:,}</td>"
        f"<td>{stage['energy_wh']['central']:.4f}</td><td>{stage['water_ml']['central']:.3f}</td>"
        f"<td>{_e(', '.join(stage['methods']))}{' (proxy)' if stage['proxy'] else ''}</td></tr>"
        for stage in footprint.get("stages") or []
    )
    return (
        '<details class="plan-toggle"><summary>Footprint: '
        f"{_e(footprint_text(footprint))}</summary>"
        '<table class="impact"><tr><th>Stage</th><th>Calls</th><th>Input tokens</th>'
        "<th>Output tokens</th><th>Wh</th><th>mL</th><th>Method</th></tr>"
        f"{rows}</table><p class=\"muted\">Method {_e(footprint.get('method_version'))}</p>"
        "</details>"
    )


def render_case(
    record: Mapping[str, Any],
    case: Mapping[str, Any],
    db_chunks: Mapping[str, Record],
) -> str:
    """Render one case: its question and plan, gold evidence, and surfaced chunks."""
    retrieved = {chunk["chunk_id"]: chunk for chunk in record.get("retrieved_chunks", [])}
    target_ranks: Mapping[str, int | None] = record.get("target_ranks") or {}
    lane_gold: Mapping[str, list[str]] = case.get("gold_evidence_by_lane") or {}
    lane_ranks: Mapping[str, Mapping[str, int | None]] = record.get("lane_target_ranks") or {}
    gold_lane_of = {chunk_id: lane for lane, ids in lane_gold.items() for chunk_id in ids}
    gold_ids = list(case.get("gold_evidence_chunk_ids") or []) + [
        chunk_id
        for chunk_id in gold_lane_of
        if chunk_id not in (case.get("gold_evidence_chunk_ids") or [])
    ]

    gold_html = []
    for chunk_id in gold_ids:
        lane = gold_lane_of.get(chunk_id)
        rank = lane_ranks.get(lane, {}).get(chunk_id) if lane else target_ranks.get(chunk_id)
        badges = [("hit", f"rank {rank}") if rank else ("miss", "not in top 10")]
        if lane:
            badges.append(("lane", f"lane {lane}"))
        chunk = retrieved.get(chunk_id) or db_chunks.get(chunk_id)
        gold_html.append(_chunk_html(chunk, chunk_id=chunk_id, badges=badges, css_class="gold"))
    if not gold_ids:
        gold_html.append('<p class="muted">No gold evidence (unanswerable case).</p>')

    retrieved_html = []
    for chunk in record.get("retrieved_chunks", []):
        badges = [("rank", f"#{chunk['rank']}")]
        css = ""
        if chunk["chunk_id"] in gold_ids:
            badges.append(("hit", "gold"))
            css = "is-gold"
        badges.extend(("lane", f"lane {name}") for name in chunk.get("lanes") or [])
        retrieved_html.append(
            _chunk_html(chunk, chunk_id=chunk["chunk_id"], badges=badges, css_class=css),
        )
    if not retrieved_html:
        retrieved_html.append('<p class="muted">Nothing retrieved.</p>')

    passed = bool(record.get("passed"))
    gap = bool(record.get("capability_gap"))
    points = "".join(f"<li>{_e(point)}</li>" for point in case.get("expected_answer_points") or [])
    notes = []
    if case.get("abstention_reason"):
        notes.append(f"<p><b>Abstention:</b> {_e(case['abstention_reason'])}</p>")
    if case.get("review_note"):
        notes.append(f"<p><b>Review note:</b> {_e(case['review_note'])}</p>")
    if case.get("reference_date"):
        notes.append(f"<p><b>Reference date:</b> {_e(case['reference_date'])}</p>")
    for label, key in (
        ("Plan mismatches", "plan_mismatches"),
        ("Stale gold IDs", "stale_chunk_ids"),
    ):
        if record.get(key):
            items = "".join(f"<li>{_e(item)}</li>" for item in record[key])
            notes.append(f'<div class="warn"><b>{label}:</b><ul>{items}</ul></div>')
    if record.get("error"):
        notes.append(f'<div class="warn"><b>Error:</b> {_e(record["error"])}</div>')

    status = "pass" if passed else "fail"
    plan_html = _plan_html(case.get("expected_plan"), record.get("applied_plan"))
    retrieved_count = len(record.get("retrieved_chunks", []))
    search_text = " ".join(
        str(part) for part in (record["case_id"], record.get("family"), case.get("question"))
    ).lower()
    return f"""
<section class="case {status}" data-status="{status}" data-kind="{"gap" if gap else "core"}"
  data-search="{_e(search_text)}" id="{_e(record["case_id"])}">
  <header>
    <span class="badge {status}">{status.upper()}</span>
    <span class="badge kind">{"capability gap" if gap else "core"}</span>
    <span class="badge">{_e(record.get("family"))}</span>
    <span class="badge">{_e(record.get("review_status"))}</span>
    <code>{_e(record["case_id"])}</code>
  </header>
  <h3>{_e(case.get("question"))}</h3>
  {f'<ul class="points">{points}</ul>' if points else ""}
  {"".join(notes)}
  <details class="plan-toggle"><summary>Plan</summary>{plan_html}</details>
  {_footprint_html(record.get("footprint"))}
  <div class="columns">
    <div><h4>Gold evidence</h4>{"".join(gold_html)}</div>
    <div><h4>Surfaced chunks (top {retrieved_count})</h4>{"".join(retrieved_html)}</div>
  </div>
</section>"""


STYLE = """
body{font:14px/1.45 system-ui,sans-serif;margin:0;background:#f6f6f4;color:#1d1d1b}
.bar{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 20px;
 display:flex;gap:12px;align-items:center;flex-wrap:wrap;z-index:2}
.bar input{padding:5px 8px;min-width:240px}
main{padding:16px 20px;max-width:1500px;margin:auto}
.case{background:#fff;border:1px solid #ddd;border-left:5px solid #2e7d32;border-radius:6px;
 padding:12px 16px;margin-bottom:18px}
.case.fail{border-left-color:#c62828}
.case h3{margin:8px 0}
header{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.badge{font-size:12px;padding:1px 7px;border-radius:10px;background:#eee}
.badge.pass,.badge.hit{background:#dcedc8;color:#1b5e20}
.badge.fail,.badge.miss{background:#ffcdd2;color:#8e0000}
.badge.lane{background:#e1f5fe;color:#01579b}
.badge.rank{background:#333;color:#fff}
.columns{display:grid;grid-template-columns:1fr 1.4fr;gap:16px}
@media (max-width:900px){.columns{grid-template-columns:1fr}}
.chunk{border:1px solid #e3e3e3;border-radius:5px;padding:6px 9px;margin:6px 0;background:#fcfcfb}
.chunk.gold{background:#fffbe6;border-color:#f0d86e}
.chunk.is-gold{background:#f1f8e9;border-color:#9ccc65}
.chunk .head{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.chunk code{font-size:11px;color:#666}
.meta{font-weight:600}
.debate{font-size:12px;color:#666;margin:2px 0}
summary{cursor:pointer}
.full{white-space:pre-wrap;margin-top:4px}
details[open] .preview,details:not([open]) .less{display:none}
.less{color:#888;font-size:12px}
.muted{color:#888}
.warn{background:#fff3e0;border-radius:5px;padding:4px 10px;margin:6px 0}
.warn ul{margin:2px 0}
.plans{display:grid;grid-template-columns:1fr 1fr;gap:12px}
pre{background:#f4f4f4;padding:8px;font-size:12px;overflow:auto;margin:0}
.points{margin:4px 0 8px;color:#333}
.impact{border-collapse:collapse;font-size:12px;margin:6px 0}
.impact td,.impact th{border:1px solid #e3e3e3;padding:2px 8px;text-align:right}
.impact td:first-child,.impact th:first-child,.impact td:last-child{text-align:left}
"""

SCRIPT = """
const q=document.getElementById('q'),s=document.getElementById('status'),
 k=document.getElementById('kind');
function apply(){const t=q.value.toLowerCase();let n=0;
 document.querySelectorAll('.case').forEach(c=>{const show=(!s.value||c.dataset.status===s.value)
  &&(!k.value||c.dataset.kind===k.value)&&(!t||c.dataset.search.includes(t));
  c.style.display=show?'':'none';if(show)n++;});
 document.getElementById('count').textContent=n+' shown';}
[q,s,k].forEach(el=>el.addEventListener('input',apply));apply();
"""


def render_report(
    records: list[Record],
    cases: Mapping[str, Mapping[str, Any]],
    db_chunks: Mapping[str, Record],
) -> str:
    """Render the whole page with summary counts and client-side filters."""
    passed = sum(1 for record in records if record.get("passed"))
    footprints = [record["footprint"] for record in records if record.get("footprint")]
    footprint_summary = ""
    if footprints:
        energy = sum(item["energy_wh"]["central"] for item in footprints)
        water = sum(item["water_ml"]["central"] for item in footprints)
        footprint_summary = (
            f"<span>{energy:.2f} Wh, {water:.1f} mL water "
            f"({energy / len(footprints):.3f} Wh per case)</span>"
        )
    sections = "".join(
        render_case(record, cases.get(record["case_id"], {}), db_chunks) for record in records
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Retrieval evaluation</title>
<style>{STYLE}</style></head><body>
<div class="bar"><b>Retrieval evaluation</b><span>{passed}/{len(records)} passed</span>
{footprint_summary}
<input id="q" placeholder="Search case, family or question">
<select id="status"><option value="">All results</option>
<option value="fail">Failed</option><option value="pass">Passed</option></select>
<select id="kind"><option value="">Core and gap</option>
<option value="core">Core</option><option value="gap">Capability gap</option></select>
<span id="count" class="muted"></span></div>
<main>{sections}</main><script>{SCRIPT}</script></body></html>
"""


def main() -> int:
    """Read the evaluation log and fixture, then write the HTML report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE_PATH)
    parser.add_argument(
        "--database",
        type=Path,
        default=DEFAULT_DATABASE_PATH,
        help="Used read-only to show gold chunks that retrieval missed",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    if not args.log_file.is_file():
        parser.error(f"Evaluation log is not available: {args.log_file}")
    with args.log_file.open(encoding="utf-8") as log_file:
        records = latest_records(log_file)
    with args.fixture.open(encoding="utf-8") as fixture_file:
        cases = {case["case_id"]: case for case in json.load(fixture_file)["cases"]}

    retrieved_ids = {
        chunk["chunk_id"] for record in records for chunk in record.get("retrieved_chunks", [])
    }
    gold_ids = {
        chunk_id
        for record in records
        for case in [cases.get(record["case_id"], {})]
        for chunk_id in [
            *(case.get("gold_evidence_chunk_ids") or []),
            *(chunk for ids in (case.get("gold_evidence_by_lane") or {}).values() for chunk in ids),
        ]
    }
    db_chunks = load_chunks(args.database, gold_ids - retrieved_ids)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_report(records, cases, db_chunks), encoding="utf-8")
    print(f"Wrote {len(records)} cases to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
