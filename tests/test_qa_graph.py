"""答疑子图测试：无据拒答、引用/一致性双闸门、一次重生成、缓存命中。"""
from __future__ import annotations

from backend.app.db.cache import get_mirror_cache
from backend.app.graphs import qa

_EVIDENCE = [{"doc_id": "demo-math-3a", "text": "1千米等于1000米。", "page": "第10页"}]


def test_no_evidence_never_answers_from_model():
    out = qa.generate({"question": "量子纠缠是什么", "evidence": []})
    assert out["refuse_reason"]
    assert "查一下" in out["answer"]


def test_evidence_block_renders_coordinates():
    block = qa._evidence_block(_EVIDENCE)
    assert block.startswith("证据1 【来源:demo-math-3a | 第10页】")
    assert "1千米等于1000米" in block


def test_evidence_block_keeps_question_no():
    block = qa._evidence_block([{"doc_id": "demo-bank", "text": "题干", "page": "第2页",
                                 "question_no": "第3题"}])
    assert "【来源:demo-bank | 第2页 | 第3题】" in block


def test_consistency_rejects_uncovered_number():
    assert qa._lexical_consistency("3千米等于3000米", _EVIDENCE) is False


def test_consistency_accepts_covered_number():
    assert qa._lexical_consistency("1千米等于1000米", _EVIDENCE) is True


def test_consistency_passes_when_no_numeric_claim():
    assert qa._lexical_consistency("长度单位需要先统一再换算", _EVIDENCE) is True


def test_verify_flags_hallucinated_citation():
    out = qa.verify({"answer": "结论【来源:ghost-doc】", "evidence": _EVIDENCE})
    assert out["citation_valid"] is False
    assert out["audit_trail"][-1]["decision"] == "fail"


def test_verify_passes_clean_answer():
    out = qa.verify({"answer": "1千米是1000米【来源:demo-math-3a | 第10页】",
                     "evidence": _EVIDENCE})
    assert out["citation_valid"] is True and out["consistency_ok"] is True


def test_route_after_verify_branches():
    assert qa.route_after_verify({"citation_valid": True, "consistency_ok": True}) == "finalize"
    assert qa.route_after_verify({"citation_valid": True, "consistency_ok": False}) \
        == "revise_or_refuse"


def test_second_revision_refuses():
    out = qa.revise_or_refuse({"answer": "x", "evidence": _EVIDENCE, "revise_attempts": 1})
    assert out["revise_attempts"] == 2
    assert out["refuse_reason"] == "答案未通过引用/一致性双闸门"
    assert out["citation_valid"] is False


def test_first_revision_without_evidence_refuses_immediately():
    out = qa.revise_or_refuse({"answer": "x", "evidence": [], "revise_attempts": 0})
    assert out["refuse_reason"]


def test_first_revision_regenerates_with_citation():
    out = qa.revise_or_refuse({"answer": "x", "evidence": _EVIDENCE,
                               "rewritten_query": "1千米是多少米", "revise_attempts": 0})
    assert out["revise_attempts"] == 1
    assert "【来源:demo-math-3a" in out["answer"]


def test_cache_lookup_miss_then_hit():
    cache = get_mirror_cache()
    cache.invalidate_corpus()
    state = {"question": "答疑缓存用例：1千米等于多少米", "grade": "小学三年级", "subject": "数学"}
    miss = qa.cache_lookup(state)
    assert miss["audit_trail"][-1]["decision"] == "miss"
    assert qa.route_after_cache(miss) == "rewrite"
    cache.put(state["question"], "1000米", "小学三年级", "数学", reviewed=True)
    out = qa.cache_lookup(state)
    assert out["cached"] is True
    assert out["answer"] == "1000米"
    assert qa.route_after_cache(out) == "finalize"
    cache.invalidate_corpus()


def test_rewrite_strips_polite_prefix():
    out = qa.rewrite_query({"question": "老师，3千米等于多少米"})
    assert out["rewritten_query"] == "3千米等于多少米"


def test_retrieve_returns_list_with_filters():
    out = qa.retrieve({"question": "1千米等于多少米", "grade": "小学三年级", "subject": "数学"})
    assert isinstance(out["evidence"], list)
    assert out["audit_trail"][-1]["node"] == "retrieve"


def test_finalize_appends_session_turn():
    session_id = "unit-test-qa-session"
    out = qa.finalize({"session_id": session_id, "answer": "1000米"})
    assert out["audit_trail"][-1]["detail"] == {"refused": False}
