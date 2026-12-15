"""批改子图测试：文本归一化、规则判分、要点覆盖率、分数夹紧、复核分流。"""
from __future__ import annotations

from backend.app.graphs import grading


def test_normalize_folds_fullwidth_and_punctuation():
    assert grading._normalize("７千米。") == "7千米"
    assert grading._normalize("A B，C。") == "abc"


def test_objective_requires_non_empty_answer():
    """空白答案不能因为参考答案也空白就被判对。"""
    out = grading.grade_objective({"items": [{"qid": "Q1", "type": "objective",
                                              "student_answer": " ", "ref_answer": "",
                                              "full_score": 3}]})
    assert out["objective_results"][0]["correct"] is False
    assert out["objective_results"][0]["score"] == 0.0


def test_objective_fullwidth_match_scores_full():
    out = grading.grade_objective({"items": [{"qid": "Q1", "type": "objective",
                                              "student_answer": "３０００", "ref_answer": "3000",
                                              "full_score": 2}]})
    res = out["objective_results"][0]
    assert res["correct"] is True and res["score"] == 2.0
    assert res["method"] == "rule_match"


def test_objective_skips_subjective_items():
    out = grading.grade_objective({"items": [{"qid": "Q2", "type": "subjective"}]})
    assert out["objective_results"] == []


def test_subjective_all_points_matched_high_confidence():
    mock = grading._mock_subjective({
        "student_answer": "先统一单位，再比较大小", "points": ["先统一单位", "再比较大小"],
        "full_score": 10})
    assert mock["score"] == 10.0 and mock["confidence"] == 0.95
    assert mock["missed_points"] == []


def test_subjective_partial_points_lowers_confidence():
    mock = grading._mock_subjective({
        "student_answer": "先统一单位", "points": ["先统一单位", "再比较大小"],
        "full_score": 10})
    assert mock["score"] == 5.0
    assert mock["confidence"] == 0.6
    assert mock["missed_points"] == ["要点2"]


def test_subjective_without_points_compares_reference():
    same = grading._mock_subjective({"student_answer": "3000米", "ref_answer": "3000米",
                                     "full_score": 5})
    diff = grading._mock_subjective({"student_answer": "3米", "ref_answer": "3000米",
                                     "full_score": 5})
    assert same["score"] == 5.0 and same["confidence"] == 0.9
    assert diff["score"] == 0.0


def test_subjective_score_is_clamped_to_full_score():
    out = grading.grade_subjective({"items": [{
        "qid": "Q3", "type": "subjective", "student_answer": "先统一单位再比较大小",
        "points": ["先统一单位", "再比较大小"], "full_score": 5}]})
    res = out["subjective_results"][0]
    assert res["score"] <= 5.0
    assert res["qid"] == "Q3"


def test_triage_low_confidence_goes_to_review_queue():
    out = grading.triage({
        "student_ref": "S-demo01",
        "items": [{"qid": "Q3"}],
        "subjective_results": [{"qid": "Q3", "confidence": 0.6}],
        "objective_results": []})
    assert out["review_status"] == "need_teacher_review"
    assert out["low_confidence_items"] == ["Q3"]


def test_triage_appeal_forces_review_even_if_confident():
    out = grading.triage({
        "student_ref": "S-demo01",
        "items": [{"qid": "Q1", "appeal": True}],
        "subjective_results": [{"qid": "Q3", "confidence": 0.95}],
        "objective_results": []})
    assert out["review_status"] == "need_teacher_review"
    assert out["low_confidence_items"] == ["Q1"]


def test_triage_clean_run_is_auto_done():
    out = grading.triage({"items": [{"qid": "Q1"}],
                          "subjective_results": [{"qid": "Q3", "confidence": 0.95}],
                          "objective_results": []})
    assert out["review_status"] == "auto_done"
    assert out["low_confidence_items"] == []


def test_comment_is_suggestion_only():
    out = grading.draft_comment({"objective_results": [{"correct": True}, {"correct": False}],
                                 "subjective_results": [{"score": 4.0}]})
    assert out["audit_trail"][-1]["decision"] == "suggestion_only"
    assert out["audit_trail"][-1]["detail"] == {"signed": False}
    assert out["comment"]


def test_comment_reflects_each_student_not_first_cached_text():
    """评语提问文本是固定模板，差异只在学情数据里，不能被语义缓存串用。"""
    good = grading.draft_comment({"objective_results": [{"correct": True}] * 8,
                                  "subjective_results": [{"score": 9.0}]})
    weak = grading.draft_comment({"objective_results": [{"correct": False}] * 8,
                                  "subjective_results": [{"score": 2.0}]})

    assert good["comment"] != weak["comment"]
    assert "8/8" in good["comment"] and "0/8" in weak["comment"]


def test_gateway_cache_key_separates_injected_mock_examples():
    from backend.app.gateway.model_gateway import ModelGateway

    gateway = ModelGateway()
    messages = [{"role": "user", "content": "固定提问模板"}]
    first = gateway.chat(messages, scene="grading", mock_example="甲同学评语")
    second = gateway.chat(messages, scene="grading", mock_example="乙同学评语")
    repeat = gateway.chat(messages, scene="grading", mock_example="甲同学评语")

    assert first.text != second.text
    assert repeat.text == first.text and repeat.cached is True
