"""备课子图测试：课标要点、大纲/课件一致性、题库优先组卷、草稿指纹可复现。"""
from __future__ import annotations

import pytest

from backend.app.graphs import lesson_prep

_BASE = {"topic": "单位换算", "grade": "小学三年级", "subject": "数学"}


def test_curriculum_points_fetched():
    out = lesson_prep.fetch_curriculum(dict(_BASE, topic="测量"))
    assert len(out["curriculum_points"]) == 3
    assert out["audit_trail"][-1]["node"] == "fetch_curriculum"


def test_curriculum_strand_mismatch_returns_empty():
    out = lesson_prep.fetch_curriculum({"topic": "不存在的主题", "grade": "小学三年级",
                                        "subject": "数学"})
    assert out["curriculum_points"] == []


def test_outline_has_five_stages():
    out = lesson_prep.draft_outline(dict(_BASE, curriculum_points=["认识千米"]))
    assert [s["stage"] for s in out["outline"]] == ["情境导入", "概念新授", "例题精讲",
                                                    "随堂练习", "小结与作业"]
    assert sum(s["minutes"] for s in out["outline"]) == 40


def test_outline_stage_mentions_topic():
    out = lesson_prep.draft_outline(dict(_BASE, curriculum_points=[]))
    assert "单位换算" in out["outline"][0]["goal"]


def test_slides_one_page_per_stage():
    outline = lesson_prep.draft_outline(_BASE)["outline"]
    out = lesson_prep.draft_slides(dict(_BASE, outline=outline))
    assert len(out["slides_content"]) == len(outline)
    assert [p["page"] for p in out["slides_content"]] == [1, 2, 3, 4, 5]


def test_slides_empty_outline_yields_no_pages():
    out = lesson_prep.draft_slides(dict(_BASE, outline=[]))
    assert out["slides_content"] == []


def test_quiz_reuses_bank_items_with_source():
    out = lesson_prep.compose_quiz(_BASE)
    assert out["quiz_items"]
    assert all(item["source"] == item["qid"] for item in out["quiz_items"])


def test_quiz_topic_mismatch_falls_back_to_no_self_invented_items():
    """题库无匹配且自创题缺评分要点 -> 一条都不采纳，不塞低质题。"""
    out = lesson_prep.compose_quiz({"topic": "不存在专题", "grade": "小学三年级",
                                    "subject": "数学"})
    assert out["quiz_items"] == []


def test_draft_id_is_deterministic():
    state = dict(_BASE, outline=[{"stage": "导入"}], slides_content=[{"page": 1}],
                 quiz_items=[{"qid": "Q1"}])
    first = lesson_prep.package_draft(dict(state))["draft_id"]
    second = lesson_prep.package_draft(dict(state))["draft_id"]
    assert first == second and len(first) == 16


def test_draft_id_changes_with_content():
    a = lesson_prep.package_draft(dict(_BASE, outline=[], slides_content=[],
                                       quiz_items=[]))["draft_id"]
    b = lesson_prep.package_draft(dict(_BASE, outline=[{"stage": "导入"}], slides_content=[],
                                       quiz_items=[]))["draft_id"]
    assert a != b


def test_package_marks_status_draft(monkeypatch):
    monkeypatch.setenv("SKIP_DB", "1")
    out = lesson_prep.package_draft(dict(_BASE, outline=[], slides_content=[], quiz_items=[]))
    assert out["draft_status"] == "draft"
    assert out["audit_trail"][-1]["decision"] == "drafted"


def test_full_graph_produces_draft(monkeypatch):
    monkeypatch.setenv("SKIP_DB", "1")
    from backend.app.graphs.lesson_prep import build_lesson_graph

    final = build_lesson_graph().invoke(dict(_BASE, audit_trail=[]))
    assert final["draft_status"] == "draft"
    assert len(final["outline"]) == 5
    assert [a["node"] for a in final["audit_trail"]] == [
        "fetch_curriculum", "draft_outline", "draft_slides", "compose_quiz", "package_draft"]
