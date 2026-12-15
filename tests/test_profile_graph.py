"""学情子图测试：知识树叶子、时间衰减掌握度、规则预警、无预警跳过归因。"""
from __future__ import annotations

import pytest

from backend.app.graphs import profile

_TREE = {"数与代数": {"单位换算": {}, "周长": {}}}


def test_leaf_nodes_of_nested_tree():
    assert set(profile._leaf_nodes(_TREE)) == {"单位换算", "周长"}


def test_leaf_nodes_flat_tree():
    assert profile._leaf_nodes({"计算": 1}) == ["计算"]


def test_mastery_decays_toward_recent_low_scores():
    out = profile.compute_mastery({
        "attempt_log": profile.load_attempts({"student_ref": "S-demo01"})["attempt_log"],
        "knowledge_tree": _TREE,
    })
    mastery = out["mastery"]
    assert mastery["单位换算"] == pytest.approx(0.353, abs=0.001)
    assert mastery["周长"] == pytest.approx(1.0, abs=0.001)


def test_parent_node_is_child_average():
    out = profile.compute_mastery({
        "attempt_log": profile.load_attempts({"student_ref": "S-demo01"})["attempt_log"],
        "knowledge_tree": _TREE,
    })
    assert out["mastery"]["数与代数"] == pytest.approx(0.6765, abs=0.002)


def test_mastery_skips_topics_without_samples():
    out = profile.compute_mastery({
        "attempt_log": profile.load_attempts({"student_ref": "S-demo01"})["attempt_log"],
        "knowledge_tree": {"数与代数": {"单位换算": {}, "体积": {}}},
    })
    assert "体积" not in out["mastery"]


def test_mastery_without_tree_uses_attempt_topics():
    out = profile.compute_mastery({
        "attempt_log": [{"hw": 1, "topic": "计算", "score_ratio": 1.0}],
        "knowledge_tree": {},
    })
    assert out["mastery"] == {"计算": 1.0}


def test_lagging_rule_needs_both_threshold_and_samples():
    """掌握度低但样本不足 3 次 -> 不下结论。"""
    out = profile.lagging_rules({"mastery": {"单位换算": 0.3},
                                 "attempt_log": [{"hw": 1, "topic": "单位换算",
                                                  "score_ratio": 0.3}]})
    assert out["lagging_nodes"] == []
    assert out["audit_trail"][-1]["decision"] == "clear"


def test_lagging_rule_triggers_on_low_mastery_with_samples():
    attempts = profile.load_attempts({"student_ref": "S-demo01"})["attempt_log"]
    out = profile.lagging_rules({"mastery": {"单位换算": 0.353}, "attempt_log": attempts})
    assert out["lagging_nodes"] == ["单位换算"]
    assert out["audit_trail"][-1]["decision"] == "warn"


def test_lagging_rule_triggers_on_sliding_trend():
    """掌握度未低于阈值，但近两次明显下滑 -> 也预警。"""
    attempts = [{"hw": 1, "topic": "周长", "score_ratio": 1.0},
                {"hw": 2, "topic": "周长", "score_ratio": 1.0},
                {"hw": 3, "topic": "周长", "score_ratio": 0.5},
                {"hw": 4, "topic": "周长", "score_ratio": 0.4}]
    out = profile.lagging_rules({"mastery": {"周长": 0.7}, "attempt_log": attempts})
    assert out["lagging_nodes"] == ["周长"]


def test_stable_scores_do_not_trigger_trend_rule():
    attempts = [{"hw": i, "topic": "周长", "score_ratio": 0.8} for i in range(1, 5)]
    out = profile.lagging_rules({"mastery": {"周长": 0.8}, "attempt_log": attempts})
    assert out["lagging_nodes"] == []


def test_attribute_skipped_without_lagging():
    out = profile.attribute({"lagging_nodes": [], "mastery": {}})
    assert out["attribution"] == "未发现掉队风险知识点。"
    assert out["audit_trail"][-1]["decision"] == "skip"


def test_attribute_explains_flagged_topic():
    out = profile.attribute({"lagging_nodes": ["单位换算"], "mastery": {"单位换算": 0.353},
                             "attempt_log": []})
    assert "单位换算" in out["attribution"]


def test_report_is_teacher_draft():
    out = profile.render_report({"mastery": {"单位换算": 0.353},
                                 "lagging_nodes": ["单位换算"], "attribution": "概念辨析"})
    assert out["audit_trail"][-1]["detail"] == {"risk": "teacher_draft"}
    assert "掌握度" in out["report"]


def test_full_profile_graph(monkeypatch):
    from backend.app.graphs.profile import build_profile_graph

    final = build_profile_graph().invoke({
        "student_ref": "S-demo01", "subject": "数学", "knowledge_tree": _TREE,
        "audit_trail": []})
    assert final["lagging_nodes"] == ["单位换算"]
    assert final["report"]
    assert [a["node"] for a in final["audit_trail"]] == [
        "load_attempts", "compute_mastery", "lagging_rules", "attribute", "render_report"]
