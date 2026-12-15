"""风险分级策略测试：三级放行条件、降级目标、教师签发强制。"""
from __future__ import annotations

from backend.app.safety.risk_policy import Decision, RiskLevel, classify, enforce

_ALL_OK = {"pii_ok": True, "citation_ok": True, "consistency_ok": True, "sensitive_ok": True}


def test_classify_mapping():
    assert classify("qa_answer") is RiskLevel.STUDENT_VISIBLE
    assert classify("grading_result") is RiskLevel.STUDENT_VISIBLE
    assert classify("lesson_draft") is RiskLevel.TEACHER_DRAFT
    assert classify("score_comment") is RiskLevel.GRADE_COMMENT


def test_unknown_content_type_defaults_to_draft():
    """未知内容类型按最低可见性处理（默认不放给学生）。"""
    assert classify("whatever_new_type") is RiskLevel.TEACHER_DRAFT


def test_teacher_draft_needs_only_pii():
    decision = enforce(RiskLevel.TEACHER_DRAFT, {"pii_ok": True})
    assert decision.allowed and decision.downgrade_to is None
    assert decision.need_teacher_review is False


def test_teacher_draft_pii_failure_is_not_downgraded():
    decision = enforce(RiskLevel.TEACHER_DRAFT, {"pii_ok": False})
    assert not decision.allowed
    assert decision.downgrade_to is None
    assert decision.need_teacher_review is False


def test_student_visible_requires_all_four_checks():
    decision = enforce(RiskLevel.STUDENT_VISIBLE, _ALL_OK)
    assert decision.allowed and not decision.reasons


def test_student_visible_failure_downgrades_to_draft_and_reviews():
    checks = dict(_ALL_OK, consistency_ok=False)
    decision = enforce(RiskLevel.STUDENT_VISIBLE, checks)
    assert not decision.allowed
    assert decision.downgrade_to is RiskLevel.TEACHER_DRAFT
    assert decision.need_teacher_review is True
    assert "consistency_ok" in decision.reasons[0]


def test_missing_check_key_fails_closed():
    """缺项按未通过处理：只给 citation_ok 不应放行。"""
    decision = enforce(RiskLevel.STUDENT_VISIBLE, {"citation_ok": True})
    assert not decision.allowed
    assert len(decision.reasons) == 3


def test_grade_comment_blocked_without_teacher_signature():
    decision = enforce(RiskLevel.GRADE_COMMENT, {"pii_ok": True, "sensitive_ok": True},
                      teacher_signed=False)
    assert not decision.allowed
    assert decision.downgrade_to is None
    assert decision.need_teacher_review is True
    assert any("签发" in r for r in decision.reasons)


def test_grade_comment_allowed_after_signature():
    decision = enforce(RiskLevel.GRADE_COMMENT, {"pii_ok": True, "sensitive_ok": True},
                      teacher_signed=True)
    assert decision.allowed
    assert decision.need_teacher_review is False


def test_signature_does_not_bypass_checks():
    """签发只解决签发项，敏感词未过依然拦。"""
    decision = enforce(RiskLevel.GRADE_COMMENT, {"pii_ok": True, "sensitive_ok": False},
                      teacher_signed=True)
    assert not decision.allowed


def test_decision_shape():
    decision = enforce(RiskLevel.STUDENT_VISIBLE, {})
    assert isinstance(decision, Decision)
    assert isinstance(decision.reasons, list) and decision.reasons
