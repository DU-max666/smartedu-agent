"""路由图边界测试：派发闸值、白名单越权、状态裁剪与结果摘取。"""
from __future__ import annotations

import pytest

from backend.app.config import get_settings
from backend.app.graphs.router_graph import (
    IntentClassifier, RouterGraph, _extract_result, _get_subgraph, _project_state,
    get_router_graph,
)


def test_threshold_boundary_exactly_at_gate():
    """置信度恰好等于闸值即放行（>= 而非 >）。"""
    g = get_router_graph()
    threshold = get_settings().intent_threshold
    state = {"intent": "qa", "intent_confidence": threshold, "allowed_agents": ["qa"]}
    assert g.route_after_intent(state) == "dispatch"


def test_threshold_boundary_just_below():
    g = get_router_graph()
    threshold = get_settings().intent_threshold
    state = {"intent": "qa", "intent_confidence": threshold - 0.0001,
             "allowed_agents": ["qa"]}
    assert g.route_after_intent(state) == "clarify_or_escalate"


def test_intent_outside_whitelist_never_dispatch():
    """意图在白名单外，即便置信度为 1 也不派发。"""
    g = get_router_graph()
    state = {"intent": "lesson", "intent_confidence": 1.0, "allowed_agents": ["qa"]}
    assert g.route_after_intent(state) == "clarify_or_escalate"


def test_confidence_never_exceeds_cap():
    clf = IntentClassifier()
    out = clf.classify("备课 教案 课件 大纲 教学设计 组卷 出题 练习卷", ["lesson"])
    assert out["intent"] == "lesson"
    assert out["confidence"] <= 0.985


def test_classify_restricted_label_becomes_out_of_scope():
    """词频最高的是 lesson，但学生白名单只含 qa/grading -> out_of_scope。"""
    final = get_router_graph().run({
        "session_id": "e1", "user_role": "student",
        "utterance": "帮我备课出教案和课件", "result_input": {"topic": "长度单位"}})
    assert final.get("intent") == "out_of_scope"
    assert not final.get("dispatch_target")


def test_unknown_role_falls_back_to_qa_only():
    final = get_router_graph().run({"session_id": "e2", "user_role": "visitor",
                                    "utterance": "你好"})
    assert final.get("allowed_agents") == ["qa"]


def test_clarify_round_one_does_not_escalate():
    final = get_router_graph().run({"session_id": "e3", "user_role": "student",
                                    "utterance": "你好", "clarify_rounds": 0})
    assert final.get("clarify_rounds") == 1
    assert final.get("escalate_review") is False
    assert final.get("clarify_question")


def test_clarify_round_two_is_last_chance():
    """max_clarify_rounds=2：第 2 轮仍澄清，第 3 轮才转复核。"""
    final = get_router_graph().run({"session_id": "e4", "user_role": "student",
                                    "utterance": "你好", "clarify_rounds": 1})
    assert final.get("clarify_rounds") == 2
    assert final.get("escalate_review") is False


def test_clarify_template_matches_suspected_intent():
    """澄清话术随疑似意图变化，而不是固定一句。"""
    g = get_router_graph()
    grading_q = g.clarify_or_escalate({"utterance": "x", "intent": "grading",
                                       "clarify_rounds": 0, "audit_trail": []})
    qa_q = g.clarify_or_escalate({"utterance": "x", "intent": "qa",
                                  "clarify_rounds": 0, "audit_trail": []})
    assert grading_q["clarify_question"] != qa_q["clarify_question"]


def test_project_state_keeps_only_declared_keys():
    payload = _project_state("grading", {
        "utterance": "批改", "result_input": {"items": [{"qid": "Q1"}],
                                             "student_ref": "S-demo01",
                                             "unrelated": "丢弃"}})
    assert set(payload) == {"items", "student_ref"}


def test_project_state_qa_defaults_question_to_utterance():
    payload = _project_state("qa", {"utterance": "3千米等于多少米", "result_input": {}})
    assert payload == {"question": "3千米等于多少米"}


def test_extract_result_drops_internal_fields():
    final = _extract_result("qa", {"answer": "A", "evidence": [1, 2], "audit_trail": [1],
                                  "citation_valid": True})
    assert set(final) == {"answer", "citation_valid"}


def test_unknown_subgraph_raises_keyerror():
    with pytest.raises(KeyError):
        _get_subgraph("not-a-graph")


def test_dispatch_records_audit_entry():
    final = get_router_graph().run({
        "session_id": "e5", "user_role": "teacher", "utterance": "帮我批改作业打分",
        "result_input": {"items": []}})
    nodes = [a["node"] for a in final.get("audit_trail", [])]
    assert nodes == ["narrow_by_role", "discern_intent", "dispatch"]


def test_compiled_graph_is_reused():
    """RouterGraph 编译一次多次调用，不重复构图。"""
    g = RouterGraph()
    assert g.compiled is g.compiled
