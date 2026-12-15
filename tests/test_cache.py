"""镜像缓存测试：写回纪律、相似刷新、学段隔离、语料版本失效、并发安全。"""
from __future__ import annotations

import threading

import pytest

from backend.app.config import get_settings
from backend.app.db.cache import CacheEntry, MirrorCache


@pytest.fixture()
def cache() -> MirrorCache:
    return MirrorCache()


def test_unreviewed_new_query_is_not_written(cache: MirrorCache):
    """未定稿且无相似定稿支撑 -> 拒绝写回，从源头阻止错误答案被复用。"""
    assert cache.put("3千米等于多少米", "3000米", "小学三年级", "数学", reviewed=False) is False
    assert cache.stats()["entries"] == 0


def test_reviewed_query_is_written_and_hit(cache: MirrorCache):
    assert cache.put("3千米等于多少米", "3000米", "小学三年级", "数学", reviewed=True) is True
    hit = cache.lookup("3千米等于多少米", "小学三年级", "数学")
    assert hit is not None
    entry, sim = hit
    assert entry.answer == "3000米"
    assert sim == pytest.approx(1.0, abs=1e-6)


def test_hit_count_grows_and_is_reported(cache: MirrorCache):
    cache.put("3千米等于多少米", "3000米", "小学三年级", "数学", reviewed=True)
    cache.lookup("3千米等于多少米", "小学三年级", "数学")
    cache.lookup("3千米等于多少米", "小学三年级", "数学")
    assert cache.stats()["total_hits"] == 2


def test_similar_refresh_keeps_reviewed_answer(cache: MirrorCache):
    """命中已有定稿条目时只刷新时间，不用机器新答案覆盖定稿。"""
    cache.put("3千米等于多少米", "3000米", "小学三年级", "数学", reviewed=True)
    assert cache.put("3千米等于多少米", "30000米（错误）", "小学三年级", "数学",
                     reviewed=False) is True
    entry, _ = cache.lookup("3千米等于多少米", "小学三年级", "数学")
    assert entry.answer == "3000米"


def test_grade_mismatch_never_hits(cache: MirrorCache):
    cache.put("3千米等于多少米", "3000米", "小学三年级", "数学", reviewed=True)
    assert cache.lookup("3千米等于多少米", "小学四年级", "数学") is None


def test_subject_mismatch_never_hits(cache: MirrorCache):
    cache.put("3千米等于多少米", "3000米", "小学三年级", "数学", reviewed=True)
    assert cache.lookup("3千米等于多少米", "小学三年级", "科学") is None


def test_corpus_version_change_invalidates_entry(cache: MirrorCache):
    """课程修订后语料版本变更，旧条目整体失效。"""
    cache.put("3千米等于多少米", "3000米", "小学三年级", "数学", reviewed=True)
    for entry in cache._entries:  # 模拟版本号变更后的历史条目
        entry.corpus_version = get_settings().corpus_version + "-legacy"
    assert cache.lookup("3千米等于多少米", "小学三年级", "数学") is None


def test_invalidate_corpus_clears_all(cache: MirrorCache):
    cache.put("3千米等于多少米", "3000米", "小学三年级", "数学", reviewed=True)
    cache.invalidate_corpus()
    assert cache.stats()["entries"] == 0
    assert cache.lookup("3千米等于多少米", "小学三年级", "数学") is None


def test_concurrent_put_and_lookup_is_consistent(cache: MirrorCache):
    """并发写入/查询不产生异常，条目总数与写入次数一致。"""
    cache.put("1千米等于多少米", "1000米", "小学三年级", "数学", reviewed=True)
    errors = []

    def worker(i: int) -> None:
        try:
            cache.put("1千米等于多少米", f"{i}000米", "小学三年级", "数学", reviewed=True)
            cache.lookup("1千米等于多少米", "小学三年级", "数学")
        except Exception as exc:  # pragma: no cover - 失败时用于报告
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert cache.stats()["entries"] == 1
    entry, _ = cache.lookup("1千米等于多少米", "小学三年级", "数学")
    assert entry.answer == "1000米"


def test_stats_shape(cache: MirrorCache):
    cache.put("3千米等于多少米", "3000米", "小学三年级", "数学", reviewed=True)
    stats = cache.stats()
    assert stats == {"entries": 1, "reviewed": 1, "total_hits": 0}


def test_entry_defaults():
    entry = CacheEntry(query="q", answer="a", grade="", subject="", query_vec=[])
    assert entry.reviewed is False
    assert entry.corpus_version == ""
