"""引用回查测试：坐标解析、未知文档、页码/题号不一致、无引用判定。"""
from __future__ import annotations

from backend.app.safety.citation_checker import check_answer, extract_citations

_EVIDENCE = [
    {"doc_id": "demo-math-3a", "text": "1千米等于1000米。", "page": "第10页"},
    {"doc_id": "demo-bank", "text": "3千米=3000米。", "page": "第2页",
     "question_no": "第3题"},
]


def test_extract_full_coordinate():
    parsed = extract_citations("结论【来源:demo-bank | 第2页 | 第3题】")
    assert parsed == [{"doc_id": "demo-bank", "page": "第2页", "question_no": "第3题"}]


def test_extract_multiple_citations():
    parsed = extract_citations("【来源:demo-math-3a | 第10页】【来源:demo-bank】")
    assert [c["doc_id"] for c in parsed] == ["demo-math-3a", "demo-bank"]
    assert parsed[1]["page"] is None


def test_valid_citation_passes():
    report = check_answer("3千米等于3000米【来源:demo-bank | 第2页 | 第3题】", _EVIDENCE)
    assert report.ok
    assert report.citations == ["demo-bank"]


def test_page_written_as_bare_number_still_matches():
    """容忍 "10" 与 "第10页" 两种写法。"""
    report = check_answer("长度单位换算【来源:demo-math-3a | 10】", _EVIDENCE)
    assert report.ok


def test_unknown_doc_flagged():
    report = check_answer("结论【来源:ghost-doc】", _EVIDENCE)
    assert not report.ok
    assert [i.kind for i in report.issues] == ["unknown_doc"]


def test_page_mismatch_flagged():
    report = check_answer("结论【来源:demo-math-3a | 第99页】", _EVIDENCE)
    assert not report.ok
    assert report.issues[0].kind == "page_mismatch"


def test_question_no_mismatch_flagged():
    report = check_answer("结论【来源:demo-bank | 第2页 | 第9题】", _EVIDENCE)
    assert not report.ok
    assert report.issues[0].kind == "page_mismatch"
    assert "题号" in report.issues[0].detail


def test_long_answer_without_citation_rejected():
    long_text = "长度单位之间的换算需要先统一单位再比较大小，这一步是所有换算题目的共同前提。" * 2
    report = check_answer(long_text, _EVIDENCE, require_citation=True)
    assert not report.ok
    assert report.issues[0].kind == "no_citation"


def test_short_answer_without_citation_allowed():
    """短答案（<=60 字）允许不带引用，避免把寒暄判成幻觉。"""
    assert check_answer("这个问题老师还需要查一下。", _EVIDENCE).ok


def test_require_citation_false_skips_check():
    long_text = "长度单位之间的换算需要先统一单位再比较大小，这一步是所有换算题目的共同前提。" * 2
    assert check_answer(long_text, _EVIDENCE, require_citation=False).ok


def test_empty_evidence_and_no_citation_long_text():
    report = check_answer("这是一段足够长的没有任何引用标注的事实性结论描述文本，长度超过六十个字符。" * 2, [])
    assert not report.ok
