"""Tests for headroom.telemetry.reporter module."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from headroom.telemetry.reporter import (
    LicenseInfo,
    UsageReporter,
)


# ---------------------------------------------------------------------------
# LicenseInfo
# ---------------------------------------------------------------------------
class TestLicenseInfo:
    def test_default_status(self):
        info = LicenseInfo(status="active")
        assert info.status == "active"
        assert info.org_id is None
        assert info.plan is None
        assert info.quota_tokens is None

    def test_to_dict_basic(self):
        info = LicenseInfo(
            status="active",
            org_id="org-123",
            org_name="Acme",
            plan="pro",
            quota_tokens=1_000_000,
        )
        d = info.to_dict()
        assert d["status"] == "active"
        assert d["org_id"] == "org-123"
        assert d["org_name"] == "Acme"
        assert d["plan"] == "pro"
        assert d["quota_tokens"] == 1_000_000
        assert "validated_at" in d

    def test_to_dict_iso_format(self):
        now = datetime(2025, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
        info = LicenseInfo(status="trial", validated_at=now)
        d = info.to_dict()
        assert d["validated_at"] == "2025-06-15T12:00:00+00:00"

    def test_to_dict_with_trial_expiry(self):
        expires = datetime(2025, 7, 15, tzinfo=timezone.utc)
        info = LicenseInfo(status="trial", trial_expires_at=expires)
        d = info.to_dict()
        assert d["trial_expires_at"] == "2025-07-15T00:00:00+00:00"

    def test_to_dict_without_trial_expiry(self):
        info = LicenseInfo(status="active")
        d = info.to_dict()
        assert d["trial_expires_at"] is None

    def test_from_dict_basic(self):
        data = {
            "status": "active",
            "org_id": "org-456",
            "org_name": "TestOrg",
            "plan": "enterprise",
            "quota_tokens": 5_000_000,
            "validated_at": "2025-06-15T12:00:00+00:00",
            "trial_expires_at": None,
        }
        info = LicenseInfo.from_dict(data)
        assert info.status == "active"
        assert info.org_id == "org-456"
        assert info.org_name == "TestOrg"
        assert info.plan == "enterprise"
        assert info.quota_tokens == 5_000_000
        assert info.trial_expires_at is None

    def test_from_dict_parses_datetime(self):
        data = {
            "status": "trial",
            "validated_at": "2025-06-15T12:00:00+00:00",
            "trial_expires_at": "2025-07-15T00:00:00+00:00",
        }
        info = LicenseInfo.from_dict(data)
        assert isinstance(info.validated_at, datetime)
        assert isinstance(info.trial_expires_at, datetime)

    def test_from_dict_missing_fields_use_defaults(self):
        data = {"status": "invalid"}
        info = LicenseInfo.from_dict(data)
        assert info.status == "invalid"
        assert info.org_id is None
        assert info.plan is None
        assert isinstance(info.validated_at, datetime)

    def test_roundtrip_to_dict_from_dict(self):
        original = LicenseInfo(
            status="active",
            org_id="org-1",
            org_name="TestOrg",
            plan="pro",
            quota_tokens=100_000,
            trial_expires_at=datetime(2025, 12, 31, tzinfo=timezone.utc),
        )
        d = original.to_dict()
        restored = LicenseInfo.from_dict(d)
        assert restored.status == original.status
        assert restored.org_id == original.org_id
        assert restored.org_name == original.org_name
        assert restored.plan == original.plan
        assert restored.quota_tokens == original.quota_tokens

    def test_from_dict_empty_status_defaults_invalid(self):
        data = {}
        info = LicenseInfo.from_dict(data)
        assert info.status == "invalid"


# ---------------------------------------------------------------------------
# UsageReporter properties
# ---------------------------------------------------------------------------
class TestUsageReporterProperties:
    def test_is_active_no_license_info(self):
        reporter = UsageReporter(license_key="test")
        assert reporter.is_active is True

    def test_is_active_with_active_license(self):
        reporter = UsageReporter(license_key="test")
        reporter._license_info = LicenseInfo(status="active")
        assert reporter.is_active is True

    def test_is_active_with_trial_license(self):
        reporter = UsageReporter(license_key="test")
        reporter._license_info = LicenseInfo(status="trial")
        assert reporter.is_active is True

    def test_is_active_with_expired_license(self):
        reporter = UsageReporter(license_key="test")
        reporter._license_info = LicenseInfo(status="expired")
        assert reporter.is_active is False

    def test_is_active_with_invalid_license(self):
        reporter = UsageReporter(license_key="test")
        reporter._license_info = LicenseInfo(status="invalid")
        assert reporter.is_active is False

    def test_should_compress_no_license_info(self):
        reporter = UsageReporter(license_key="test")
        assert reporter.should_compress is True

    def test_should_compress_active_license(self):
        reporter = UsageReporter(license_key="test")
        reporter._license_info = LicenseInfo(status="active")
        assert reporter.should_compress is True

    def test_should_compress_trial_license(self):
        reporter = UsageReporter(license_key="test")
        reporter._license_info = LicenseInfo(status="trial")
        assert reporter.should_compress is True

    def test_should_compress_expired_within_grace(self):
        reporter = UsageReporter(license_key="test")
        reporter._license_info = LicenseInfo(
            status="expired",
            validated_at=datetime.now(timezone.utc) - timedelta(hours=1),
        )
        assert reporter.should_compress is True

    def test_should_compress_expired_outside_grace(self):
        reporter = UsageReporter(license_key="test")
        reporter._license_info = LicenseInfo(
            status="expired",
            validated_at=datetime.now(timezone.utc) - timedelta(days=10),
        )
        assert reporter.should_compress is False

    def test_should_compress_invalid_fails_open(self):
        reporter = UsageReporter(license_key="test")
        reporter._license_info = LicenseInfo(status="invalid")
        assert reporter.should_compress is True


# ---------------------------------------------------------------------------
# UsageReporter cache
# ---------------------------------------------------------------------------
class TestUsageReporterCache:
    def test_save_and_load_cache(self, tmp_path: Path):
        cache_path = tmp_path / "license_cache.json"
        reporter = UsageReporter(license_key="test", cache_path=cache_path)
        reporter._license_info = LicenseInfo(
            status="active",
            org_id="org-1",
            org_name="Test",
            plan="pro",
        )
        reporter._save_cache()

        assert cache_path.exists()
        data = json.loads(cache_path.read_text())
        assert data["status"] == "active"

    def test_load_cache_within_grace(self, tmp_path: Path):
        cache_path = tmp_path / "license_cache.json"
        info = LicenseInfo(
            status="active",
            org_id="org-1",
            validated_at=datetime.now(timezone.utc) - timedelta(hours=1),
        )
        cache_path.write_text(json.dumps(info.to_dict()))

        reporter = UsageReporter(license_key="test", cache_path=cache_path)
        loaded = reporter._load_cache_or_default()
        assert loaded.status == "active"

    def test_load_cache_expired_outside_grace(self, tmp_path: Path):
        cache_path = tmp_path / "license_cache.json"
        info = LicenseInfo(
            status="active",
            org_id="org-1",
            validated_at=datetime.now(timezone.utc) - timedelta(days=10),
        )
        cache_path.write_text(json.dumps(info.to_dict()))

        reporter = UsageReporter(license_key="test", cache_path=cache_path)
        loaded = reporter._load_cache_or_default()
        assert loaded.status == "expired"

    def test_load_cache_missing_file(self, tmp_path: Path):
        cache_path = tmp_path / "nonexistent.json"
        reporter = UsageReporter(license_key="test", cache_path=cache_path)
        loaded = reporter._load_cache_or_default()
        assert loaded.status == "expired"

    def test_load_cache_corrupt_json(self, tmp_path: Path):
        cache_path = tmp_path / "license_cache.json"
        cache_path.write_text("not valid json{{{")
        reporter = UsageReporter(license_key="test", cache_path=cache_path)
        loaded = reporter._load_cache_or_default()
        assert loaded.status == "expired"

    def test_save_cache_creates_parent_dirs(self, tmp_path: Path):
        cache_path = tmp_path / "nested" / "dir" / "cache.json"
        reporter = UsageReporter(license_key="test", cache_path=cache_path)
        reporter._license_info = LicenseInfo(status="trial")
        reporter._save_cache()
        assert cache_path.exists()

    def test_save_cache_no_license_is_noop(self, tmp_path: Path):
        cache_path = tmp_path / "cache.json"
        reporter = UsageReporter(license_key="test", cache_path=cache_path)
        reporter._license_info = None
        reporter._save_cache()
        assert not cache_path.exists()


# ---------------------------------------------------------------------------
# UsageReporter init
# ---------------------------------------------------------------------------
class TestUsageReporterInit:
    def test_default_cloud_url(self):
        reporter = UsageReporter(license_key="hlk_test")
        assert "headroomlabs" in reporter._cloud_url

    def test_custom_cloud_url(self):
        reporter = UsageReporter(license_key="test", cloud_url="https://custom.example.com/")
        assert reporter._cloud_url == "https://custom.example.com"

    def test_custom_report_interval(self):
        reporter = UsageReporter(license_key="test", report_interval=60)
        assert reporter._report_interval == 60

    def test_initial_state(self):
        reporter = UsageReporter(license_key="test")
        assert reporter._license_info is None
        assert reporter._proxy is None
        assert reporter._task is None
        assert reporter._stopped is False
