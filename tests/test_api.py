"""API 层测试：鉴权/角色收口、统一入口派发、SSE、复核队列与缓存写回、静态页。"""
from __future__ import annotations

import itertools
import os

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app

_ip_seq = itertools.count(1)


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


def _hdr(role: str, ref: str = "") -> dict:
    """唯一 X-Forwarded-For 隔离令牌桶，避免测试之间触发限流。"""
    return {"X-Huixue-Key": os.getenv("HUIXUE_API_KEY", "dev-local-key"),
            "X-User-Role": role, "X-User-Ref": ref,
            "X-Forwarded-For": f"10.0.0.{next(_ip_seq) % 250}"}


def teacher() -> dict:
    return _hdr("teacher", "T-001")


def student() -> dict:
    return _hdr("student", "S-demo01")


def test_healthz_reports_mock_mode(client: TestClient):
    res = client.get("/healthz")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok" and body["mock_mode"] is True
    assert "corpus" in body


def test_root_serves_workbench_page(client: TestClient):
    res = client.get("/")
    assert res.status_code == 200
    assert "慧学" in res.text
    assert "/healthz" in res.text


def test_missing_key_is_401(client: TestClient):
    res = client.post("/api/v1/chat", json={"utterance": "你好"})
    assert res.status_code == 401


def test_invalid_role_is_403(client: TestClient):
    res = client.post("/api/v1/chat", json={"utterance": "你好"}, headers=_hdr("admin"))
    assert res.status_code == 403


def test_student_plaintext_ref_is_403(client: TestClient):
    res = client.post("/api/v1/chat", json={"utterance": "你好"}, headers=_hdr("student", "zhang.san"))
    assert res.status_code == 403


def test_student_empty_ref_is_403(client: TestClient):
    """学生/家长必须携带脱敏代号，缺省不放过。"""
    res = client.post("/api/v1/chat", json={"utterance": "你好"}, headers=_hdr("student"))
    assert res.status_code == 403


def test_student_anon_ref_is_allowed(client: TestClient):
    res = client.post("/api/v1/chat", json={"utterance": "你好"},
                      headers=_hdr("student", "S-anon"))
    assert res.status_code == 200


def test_chat_dispatches_grading_for_teacher(client: TestClient):
    res = client.post("/api/v1/chat",
                      json={"utterance": "帮我批改作业打分",
                            "result_input": {"items": []}},
                      headers=teacher())
    body = res.json()
    assert body["intent"] == "grading"
    assert body["dispatch_target"] == "grading"
    assert body["confidence"] >= 0.92


def test_chat_blocks_student_lesson_intent(client: TestClient):
    body = client.post("/api/v1/chat", json={"utterance": "帮我备课写教案和课件"},
                       headers=student()).json()
    assert body["intent"] == "out_of_scope"
    assert body["dispatch_target"] == ""


def test_chat_unmaskable_pii_escalates(client: TestClient):
    """15 位数字既非手机号也非完整身份证号，边界不可靠 -> 拒答转人工。"""
    body = client.post("/api/v1/chat", json={"utterance": "我的证件号 110101199003071 是什么"},
                       headers=student()).json()
    assert body["escalate_review"] is True
    assert "隐私" in body["answer"]


def test_chat_masks_pii_before_dispatch(client: TestClient):
    """手机号可脱敏 -> 正常派发，且答案里不出现明文手机号。"""
    body = client.post("/api/v1/chat", json={"utterance": "老师，我住在13800138000附近，长度单位怎么换算"},
                       headers=student()).json()
    assert body["escalate_review"] is False
    assert "13800138000" not in body["answer"]


def test_chat_stream_pushes_route_event(client: TestClient):
    res = client.get("/api/v1/chat/stream", params={"q": "你好"}, headers=teacher())
    assert res.status_code == 200
    assert "event: route" in res.text
    assert "event: done" in res.text


def test_qa_ask_refuses_sensitive_topic(client: TestClient):
    body = client.post("/api/v1/qa/ask", json={"question": "最近很压抑，想过自杀"},
                       headers=student()).json()
    assert body["refuse_reason"] == "sensitive_topic"
    assert body["review_status"] == "escalated"


def test_qa_ask_rejects_unmaskable_identity(client: TestClient):
    res = client.post("/api/v1/qa/ask", json={"question": "证件号 110101199003071 能查吗"},
                      headers=student())
    assert res.status_code == 422


def test_qa_ask_without_evidence_refuses(client: TestClient):
    body = client.post("/api/v1/qa/ask",
                       json={"question": "量子纠缠的数学定义是什么", "grade": "小学三年级",
                             "subject": "数学"}, headers=student()).json()
    assert body["refuse_reason"]
    assert body["answer"]


def test_qa_finalize_requires_teacher(client: TestClient):
    res = client.post("/api/v1/qa/review-finalize",
                      json={"question": "q", "answer": "a"}, headers=student())
    assert res.status_code == 403


def test_qa_finalize_writes_cache(client: TestClient):
    body = client.post("/api/v1/qa/review-finalize",
                       json={"question": "接口定稿用例：1千米等于多少米", "answer": "1000米",
                             "grade": "小学三年级", "subject": "数学"},
                       headers=teacher()).json()
    assert body["cached"] is True


def test_lesson_draft_requires_teacher(client: TestClient):
    res = client.post("/api/v1/lesson/draft", json={"subject": "数学", "topic": "单位换算"},
                      headers=student())
    assert res.status_code == 403


def test_lesson_draft_returns_draft(client: TestClient, monkeypatch):
    monkeypatch.setenv("SKIP_DB", "1")
    body = client.post("/api/v1/lesson/draft",
                       json={"subject": "数学", "grade": "小学三年级", "topic": "单位换算"},
                       headers=teacher()).json()
    assert body["draft_status"] == "draft"
    assert len(body["draft_id"]) == 16 and body["outline"]


def test_lesson_draft_requires_subject(client: TestClient):
    res = client.post("/api/v1/lesson/draft", json={"topic": "单位换算"}, headers=teacher())
    assert res.status_code == 422


def test_profile_student_cannot_read_others(client: TestClient):
    res = client.post("/api/v1/profile/report", json={"student_ref": "S-demo02"},
                      headers=student())
    assert res.status_code == 403


def test_profile_student_reads_self(client: TestClient):
    body = client.post("/api/v1/profile/report",
                       json={"student_ref": "S-demo01",
                             "knowledge_tree": {"数与代数": {"单位换算": {}}}},
                       headers=student()).json()
    assert body["risk_level"] == "teacher_draft"
    assert body["lagging_nodes"] == ["单位换算"]


def test_profile_lagging_and_attribution(client: TestClient):
    body = client.post("/api/v1/profile/report",
                       json={"student_ref": "S-demo01", "subject": "数学",
                             "knowledge_tree": {"数与代数": {"单位换算": {}, "周长": {}}}},
                       headers=teacher()).json()
    assert body["lagging_nodes"] == ["单位换算"]
    assert "单位换算" in body["attribution"]


def test_admin_review_queue_forbidden_for_student(client: TestClient):
    assert client.get("/api/v1/admin/review-queue", headers=student()).status_code == 403


def test_admin_review_queue_lists_tasks(client: TestClient):
    body = client.get("/api/v1/admin/review-queue", headers=teacher()).json()
    assert set(body) == {"tasks", "count"}


def test_admin_review_decision_rejects_unknown_verb(client: TestClient):
    res = client.post("/api/v1/admin/review-decision",
                      json={"task_id": "RV-1", "decision": "maybe"}, headers=teacher())
    assert res.status_code == 422


def test_admin_review_approve_writes_cache(client: TestClient):
    body = client.post("/api/v1/admin/review-decision",
                       json={"task_id": "RV-unit-test-0001", "decision": "approve",
                             "final_answer": "1000米"}, headers=teacher()).json()
    assert body["written_to_cache"] is True


def test_admin_reject_never_writes_cache(client: TestClient):
    body = client.post("/api/v1/admin/review-decision",
                       json={"task_id": "RV-unit-test-0002", "decision": "reject",
                             "final_answer": "不应写回"}, headers=teacher()).json()
    assert body["written_to_cache"] is False


def test_admin_cache_stats_shape(client: TestClient):
    body = client.get("/api/v1/admin/cache-stats", headers=teacher()).json()
    assert set(body) == {"entries", "reviewed", "total_hits"}
    assert body["entries"] >= 1


def test_admin_audit_returns_memory_fallback(client: TestClient, monkeypatch):
    monkeypatch.setenv("SKIP_DB", "1")
    client.post("/api/v1/chat", json={"utterance": "你好"}, headers=teacher())
    body = client.get("/api/v1/admin/audit", params={"limit": 5}, headers=teacher()).json()
    assert body["source"] == "memory"
    assert any(item["action"] == "chat" for item in body["items"])
