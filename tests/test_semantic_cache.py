"""Tests for headroom.proxy.semantic_cache module."""

from __future__ import annotations

import pytest

from headroom.proxy.semantic_cache import SemanticCache


@pytest.fixture
def cache():
    return SemanticCache(max_entries=10, ttl_seconds=3600)


# ---------------------------------------------------------------------------
# _compute_key
# ---------------------------------------------------------------------------
class TestComputeKey:
    def test_deterministic(self):
        cache = SemanticCache()
        msgs = [{"role": "user", "content": "hello"}]
        k1 = cache._compute_key(msgs, "gpt-4")
        k2 = cache._compute_key(msgs, "gpt-4")
        assert k1 == k2

    def test_different_model_different_key(self):
        cache = SemanticCache()
        msgs = [{"role": "user", "content": "hello"}]
        k1 = cache._compute_key(msgs, "gpt-4")
        k2 = cache._compute_key(msgs, "claude-3")
        assert k1 != k2

    def test_different_messages_different_key(self):
        cache = SemanticCache()
        k1 = cache._compute_key([{"role": "user", "content": "hello"}], "gpt-4")
        k2 = cache._compute_key([{"role": "user", "content": "world"}], "gpt-4")
        assert k1 != k2

    def test_key_is_32_char_hex(self):
        cache = SemanticCache()
        key = cache._compute_key([{"role": "user", "content": "test"}], "model")
        assert len(key) == 32
        assert all(c in "0123456789abcdef" for c in key)


# ---------------------------------------------------------------------------
# set and get
# ---------------------------------------------------------------------------
class TestSetAndGet:
    async def test_set_and_get_hit(self, cache):
        msgs = [{"role": "user", "content": "hello"}]
        await cache.set(msgs, "gpt-4", b"response body", {"content-type": "application/json"})
        entry = await cache.get(msgs, "gpt-4")
        assert entry is not None
        assert entry.response_body == b"response body"
        assert entry.response_headers == {"content-type": "application/json"}

    async def test_get_miss(self, cache):
        msgs = [{"role": "user", "content": "nonexistent"}]
        entry = await cache.get(msgs, "gpt-4")
        assert entry is None

    async def test_get_increments_hit_count(self, cache):
        msgs = [{"role": "user", "content": "hello"}]
        await cache.set(msgs, "gpt-4", b"body", {})
        await cache.get(msgs, "gpt-4")
        await cache.get(msgs, "gpt-4")
        entry = await cache.get(msgs, "gpt-4")
        assert entry is not None
        assert entry.hit_count == 3

    async def test_expired_entry_removed(self):
        cache = SemanticCache(max_entries=10, ttl_seconds=0)
        msgs = [{"role": "user", "content": "hello"}]
        await cache.set(msgs, "gpt-4", b"body", {})
        # Entry created with ttl_seconds=0, should be expired immediately
        import asyncio

        await asyncio.sleep(0.01)
        entry = await cache.get(msgs, "gpt-4")
        assert entry is None

    async def test_update_existing_entry(self, cache):
        msgs = [{"role": "user", "content": "hello"}]
        await cache.set(msgs, "gpt-4", b"old body", {})
        await cache.set(msgs, "gpt-4", b"new body", {})
        entry = await cache.get(msgs, "gpt-4")
        assert entry is not None
        assert entry.response_body == b"new body"


# ---------------------------------------------------------------------------
# LRU eviction
# ---------------------------------------------------------------------------
class TestLRUEviction:
    async def test_evicts_oldest_when_full(self):
        cache = SemanticCache(max_entries=3, ttl_seconds=3600)
        for i in range(4):
            msgs = [{"role": "user", "content": f"msg-{i}"}]
            await cache.set(msgs, "gpt-4", f"body-{i}".encode(), {})

        # First entry should be evicted
        entry = await cache.get([{"role": "user", "content": "msg-0"}], "gpt-4")
        assert entry is None

        # Last entries should still be present
        entry = await cache.get([{"role": "user", "content": "msg-3"}], "gpt-4")
        assert entry is not None

    async def test_access_refreshes_lru_position(self):
        cache = SemanticCache(max_entries=3, ttl_seconds=3600)
        msgs0 = [{"role": "user", "content": "msg-0"}]
        msgs1 = [{"role": "user", "content": "msg-1"}]
        msgs2 = [{"role": "user", "content": "msg-2"}]

        await cache.set(msgs0, "m", b"0", {})
        await cache.set(msgs1, "m", b"1", {})
        await cache.set(msgs2, "m", b"2", {})

        # Access msg-0 to refresh it
        await cache.get(msgs0, "m")

        # Add msg-3, should evict msg-1 (oldest unused)
        msgs3 = [{"role": "user", "content": "msg-3"}]
        await cache.set(msgs3, "m", b"3", {})

        assert await cache.get(msgs0, "m") is not None
        assert await cache.get(msgs1, "m") is None
        assert await cache.get(msgs3, "m") is not None


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------
class TestCacheStats:
    async def test_empty_stats(self, cache):
        stats = await cache.stats()
        assert stats["entries"] == 0
        assert stats["max_entries"] == 10
        assert stats["total_hits"] == 0
        assert stats["ttl_seconds"] == 3600

    async def test_stats_after_entries(self, cache):
        msgs = [{"role": "user", "content": "hello"}]
        await cache.set(msgs, "gpt-4", b"body", {})
        await cache.get(msgs, "gpt-4")
        stats = await cache.stats()
        assert stats["entries"] == 1
        assert stats["total_hits"] == 1


# ---------------------------------------------------------------------------
# clear
# ---------------------------------------------------------------------------
class TestCacheClear:
    async def test_clear_removes_all(self, cache):
        for i in range(5):
            await cache.set([{"role": "user", "content": f"msg-{i}"}], "m", b"b", {})
        await cache.clear()
        stats = await cache.stats()
        assert stats["entries"] == 0


# ---------------------------------------------------------------------------
# get_memory_stats
# ---------------------------------------------------------------------------
class TestMemoryStats:
    async def test_memory_stats_shape(self, cache):
        await cache.set([{"role": "user", "content": "hi"}], "m", b"body", {"k": "v"})
        stats = cache.get_memory_stats()
        assert stats.name == "semantic_cache"
        assert stats.entry_count == 1
        assert stats.size_bytes > 0

    async def test_memory_stats_empty(self, cache):
        stats = cache.get_memory_stats()
        assert stats.entry_count == 0
        assert stats.hits == 0
