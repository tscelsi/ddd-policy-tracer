"""Tests for the static HTML retrieval evaluation report."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "render_rag_eval_report",
    Path(__file__).resolve().parents[2] / "scripts" / "render_rag_eval_report.py",
)
assert _SPEC is not None
assert _SPEC.loader is not None
report = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(report)


def _metadata(name: str) -> str:
    return json.dumps(
        {"doc_metadata": {"sitting_date": "2025-02-12", "talker": {"name": name}}},
    )


def test_latest_record_per_case_wins() -> None:
    """Show only the most recent run of each case when the log has several."""
    lines = [
        json.dumps({"case_id": "a", "passed": False}),
        json.dumps({"case_id": "b", "passed": False}),
        json.dumps({"case_id": "a", "passed": True}),
    ]

    records = report.latest_records(lines)

    assert [(r["case_id"], r["passed"]) for r in records] == [("b", False), ("a", True)]


def test_report_marks_gold_hits_and_shows_missed_gold_text() -> None:
    """Highlight surfaced gold and fill missed gold from the database lookup."""
    record = {
        "case_id": "case-1",
        "passed": False,
        "family": "stance",
        "target_ranks": {"chunk_hit": 2, "chunk_missed": None},
        "retrieved_chunks": [
            {
                "rank": 1,
                "chunk_id": "chunk_other",
                "chunk_text": "<b>other</b>",
                "metadata": _metadata("Smith, Jo"),
                "lanes": ["2024"],
            },
            {
                "rank": 2,
                "chunk_id": "chunk_hit",
                "chunk_text": "hit text",
                "metadata": _metadata("Haines, Helen"),
            },
        ],
    }
    case = {"question": "Why?", "gold_evidence_chunk_ids": ["chunk_hit", "chunk_missed"]}
    db_chunks = {"chunk_missed": {"chunk_text": "missed text", "metadata": _metadata("Lee, Al")}}

    page = report.render_report([record], {"case-1": case}, db_chunks)

    assert "rank 2" in page
    assert "not in top 10" in page
    assert "missed text" in page
    assert "lane 2024" in page
    assert "&lt;b&gt;other&lt;/b&gt;" in page
    assert "Haines, Helen" in page


def test_report_shows_round_and_case_footprint() -> None:
    """Total the round's energy and water in the header and split each case by stage."""
    footprint = {
        "method_version": "test-1",
        "proxy": False,
        "energy_wh": {"low": 0.1, "central": 0.25, "high": 0.5},
        "water_ml": {"low": 0.4, "central": 1.0, "high": 2.0},
        "onsite_water_ml": {"low": 0.0, "central": 0.1, "high": 0.2},
        "stages": [
            {
                "stage": "metadata_filter",
                "calls": 1,
                "input_tokens": 1500,
                "output_tokens": 120,
                "energy_wh": {"low": 0.1, "central": 0.25, "high": 0.5},
                "water_ml": {"low": 0.4, "central": 1.0, "high": 2.0},
                "methods": ["token_profile"],
                "proxy": False,
            },
        ],
    }
    records = [
        {"case_id": "a", "passed": True, "footprint": footprint},
        {"case_id": "b", "passed": True, "footprint": footprint},
        {"case_id": "old", "passed": True},
    ]

    html = report.render_report(records, {}, {})

    assert "0.50 Wh, 2.0 mL water (0.250 Wh per case)" in html
    assert "Footprint: 0.250 Wh (0.100-0.500), 1.00 mL water" in html
    assert "<td>metadata_filter</td><td>1</td><td>1,500</td><td>120</td>" in html
