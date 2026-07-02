"""Tests for headroom.proxy.rate_limiter module."""

from __future__ import annotations

import time

import pytest

from headroom.proxy.rate_limiter import TokenBucketRateLimiter


@pytest.fixture
def limiter():
    return TokenBucketRateLimiter(requests_per_minute=60, tokens_per_minute=100_000)


# ---------------------------------------------------------------------------
# Basic construction
# ---------------------------------------------------------------------------
class TestTokenBucketConstruction:
    def test_default_rates(self):
        limiter = TokenBucketRateLimiter()
        assert limiter.requests_per_minute == 60
        assert limiter.tokens_per_minute == 100_000

    def test_custom_rates(self):
        limiter = TokenBucketRateLimiter(requests_per_minute=10, tokens_per_minute=5000)
        assert limiter.requests_per_minute == 10
        assert limiter.tokens_per_minute == 5000


# ---------------------------------------------------------------------------
# check_request
# ---------------------------------------------------------------------------
class TestCheckRequest:
    async def test_first_request_allowed(self, limiter):
        allowed, wait = await limiter.check_request("user-1")
        assert allowed is True
        assert wait == 0

    async def test_requests_within_limit(self, limiter):
        for _ in range(10):
            allowed, _ = await limiter.check_request("user-1")
            assert allowed is True

    async def test_exceeding_limit_denied(self):
        limiter = TokenBucketRateLimiter(requests_per_minute=2, tokens_per_minute=100_000)
        # Consume all tokens
        await limiter.check_request("user-1")
        await limiter.check_request("user-1")
        allowed, wait = await limiter.check_request("user-1")
        assert allowed is False
        assert wait > 0

    async def test_different_keys_independent(self, limiter):
        allowed1, _ = await limiter.check_request("user-1")
        allowed2, _ = await limiter.check_request("user-2")
        assert allowed1 is True
        assert allowed2 is True


# ---------------------------------------------------------------------------
# check_tokens
# ---------------------------------------------------------------------------
class TestCheckTokens:
    async def test_tokens_within_limit(self, limiter):
        allowed, wait = await limiter.check_tokens("user-1", 100)
        assert allowed is True
        assert wait == 0

    async def test_tokens_exceeding_limit(self):
        limiter = TokenBucketRateLimiter(requests_per_minute=60, tokens_per_minute=100)
        allowed, wait = await limiter.check_tokens("user-1", 200)
        assert allowed is False
        assert wait > 0

    async def test_tokens_exactly_at_limit(self):
        limiter = TokenBucketRateLimiter(requests_per_minute=60, tokens_per_minute=1000)
        allowed, _ = await limiter.check_tokens("user-1", 1000)
        assert allowed is True


# ---------------------------------------------------------------------------
# _refill
# ---------------------------------------------------------------------------
class TestRefill:
    def test_refill_increases_tokens(self):
        from headroom.proxy.models import RateLimitState

        limiter = TokenBucketRateLimiter(requests_per_minute=60)
        state = RateLimitState(tokens=0.0, last_update=time.time() - 10)
        result = limiter._refill(state, 60.0)
        assert result > 0

    def test_refill_caps_at_max(self):
        from headroom.proxy.models import RateLimitState

        limiter = TokenBucketRateLimiter(requests_per_minute=60)
        state = RateLimitState(tokens=50.0, last_update=time.time() - 120)
        result = limiter._refill(state, 60.0)
        assert result <= 60.0

    def test_refill_recent_minimal(self):
        from headroom.proxy.models import RateLimitState

        limiter = TokenBucketRateLimiter(requests_per_minute=60)
        state = RateLimitState(tokens=30.0, last_update=time.time())
        result = limiter._refill(state, 60.0)
        assert abs(result - 30.0) < 1.0


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------
class TestStats:
    async def test_stats_shape(self, limiter):
        stats = await limiter.stats()
        assert "requests_per_minute" in stats
        assert "tokens_per_minute" in stats
        assert "active_keys" in stats
        assert stats["requests_per_minute"] == 60
        assert stats["tokens_per_minute"] == 100_000

    async def test_active_keys_grows(self, limiter):
        await limiter.check_request("key-1")
        await limiter.check_request("key-2")
        stats = await limiter.stats()
        assert stats["active_keys"] == 2


# ---------------------------------------------------------------------------
# _cleanup_stale_buckets
# ---------------------------------------------------------------------------
class TestCleanup:
    async def test_cleanup_removes_stale(self):
        from headroom.proxy.models import RateLimitState

        limiter = TokenBucketRateLimiter()
        stale_time = time.time() - 700  # 11+ minutes ago
        limiter._request_buckets["stale-key"] = RateLimitState(tokens=60, last_update=stale_time)
        limiter._token_buckets["stale-key"] = RateLimitState(tokens=100000, last_update=stale_time)
        await limiter._cleanup_stale_buckets()
        assert "stale-key" not in limiter._request_buckets
        assert "stale-key" not in limiter._token_buckets

    async def test_cleanup_keeps_fresh(self):
        limiter = TokenBucketRateLimiter()
        await limiter.check_request("fresh-key")
        await limiter._cleanup_stale_buckets()
        assert "fresh-key" in limiter._request_buckets
