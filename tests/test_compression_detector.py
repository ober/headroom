"""Tests for headroom.compression.detector module."""

from __future__ import annotations

from headroom.compression.detector import (
    _CODE_LABELS,
    _LOG_LABELS,
    _MARKDOWN_LABELS,
    _STRUCTURED_LABELS,
    ContentType,
    DetectionResult,
    FallbackDetector,
    MagikaDetector,
    _magika_available,
    get_detector,
)


# ---------------------------------------------------------------------------
# ContentType enum
# ---------------------------------------------------------------------------
class TestContentType:
    def test_values(self):
        assert ContentType.JSON.value == "json"
        assert ContentType.CODE.value == "code"
        assert ContentType.LOG.value == "log"
        assert ContentType.DIFF.value == "diff"
        assert ContentType.MARKDOWN.value == "markdown"
        assert ContentType.TEXT.value == "text"
        assert ContentType.UNKNOWN.value == "unknown"


# ---------------------------------------------------------------------------
# DetectionResult
# ---------------------------------------------------------------------------
class TestDetectionResult:
    def test_basic_creation(self):
        r = DetectionResult(content_type=ContentType.JSON, confidence=0.95, raw_label="json")
        assert r.content_type == ContentType.JSON
        assert r.confidence == 0.95
        assert r.raw_label == "json"
        assert r.language is None
        assert r.metadata == {}

    def test_with_language(self):
        r = DetectionResult(
            content_type=ContentType.CODE, confidence=0.9, raw_label="python", language="python"
        )
        assert r.language == "python"

    def test_with_metadata(self):
        r = DetectionResult(
            content_type=ContentType.TEXT,
            confidence=0.5,
            raw_label="text",
            metadata={"key": "val"},
        )
        assert r.metadata == {"key": "val"}


# ---------------------------------------------------------------------------
# Label sets
# ---------------------------------------------------------------------------
class TestLabelSets:
    def test_code_labels_contains_common_languages(self):
        assert "python" in _CODE_LABELS
        assert "javascript" in _CODE_LABELS
        assert "rust" in _CODE_LABELS
        assert "go" in _CODE_LABELS

    def test_structured_labels_contains_json(self):
        assert "json" in _STRUCTURED_LABELS
        assert "yaml" in _STRUCTURED_LABELS
        assert "xml" in _STRUCTURED_LABELS

    def test_log_labels(self):
        assert "log" in _LOG_LABELS
        assert "syslog" in _LOG_LABELS

    def test_markdown_labels(self):
        assert "markdown" in _MARKDOWN_LABELS
        assert "rst" in _MARKDOWN_LABELS

    def test_no_overlap_between_sets(self):
        assert not (_CODE_LABELS & _STRUCTURED_LABELS)
        assert not (_CODE_LABELS & _LOG_LABELS)
        assert not (_CODE_LABELS & _MARKDOWN_LABELS)


# ---------------------------------------------------------------------------
# MagikaDetector._map_label (tested via FallbackDetector pattern)
# ---------------------------------------------------------------------------
class TestMagikaDetectorMapLabel:
    def test_map_code_label(self):
        detector = MagikaDetector.__new__(MagikaDetector)
        detector.min_confidence = 0.5
        ct, lang = detector._map_label("python")
        assert ct == ContentType.CODE
        assert lang == "python"

    def test_map_json_label(self):
        detector = MagikaDetector.__new__(MagikaDetector)
        detector.min_confidence = 0.5
        ct, lang = detector._map_label("json")
        assert ct == ContentType.JSON
        assert lang is None

    def test_map_jsonl_label(self):
        detector = MagikaDetector.__new__(MagikaDetector)
        detector.min_confidence = 0.5
        ct, lang = detector._map_label("jsonl")
        assert ct == ContentType.JSON

    def test_map_yaml_label(self):
        detector = MagikaDetector.__new__(MagikaDetector)
        detector.min_confidence = 0.5
        ct, lang = detector._map_label("yaml")
        assert ct == ContentType.JSON

    def test_map_log_label(self):
        detector = MagikaDetector.__new__(MagikaDetector)
        detector.min_confidence = 0.5
        ct, lang = detector._map_label("log")
        assert ct == ContentType.LOG

    def test_map_markdown_label(self):
        detector = MagikaDetector.__new__(MagikaDetector)
        detector.min_confidence = 0.5
        ct, lang = detector._map_label("markdown")
        assert ct == ContentType.MARKDOWN

    def test_map_diff_label(self):
        detector = MagikaDetector.__new__(MagikaDetector)
        detector.min_confidence = 0.5
        ct, lang = detector._map_label("diff")
        assert ct == ContentType.DIFF

    def test_map_text_label(self):
        detector = MagikaDetector.__new__(MagikaDetector)
        detector.min_confidence = 0.5
        ct, lang = detector._map_label("txt")
        assert ct == ContentType.TEXT

    def test_map_unknown_label_defaults_text(self):
        detector = MagikaDetector.__new__(MagikaDetector)
        detector.min_confidence = 0.5
        ct, lang = detector._map_label("something_unknown")
        assert ct == ContentType.TEXT

    def test_map_case_insensitive(self):
        detector = MagikaDetector.__new__(MagikaDetector)
        detector.min_confidence = 0.5
        ct, lang = detector._map_label("Python")
        assert ct == ContentType.CODE
        assert lang == "python"


# ---------------------------------------------------------------------------
# FallbackDetector
# ---------------------------------------------------------------------------
class TestFallbackDetector:
    def test_empty_content_returns_unknown(self):
        detector = FallbackDetector()
        result = detector.detect("")
        assert result.content_type == ContentType.UNKNOWN
        assert result.confidence == 0.0

    def test_whitespace_only_returns_unknown(self):
        detector = FallbackDetector()
        result = detector.detect("   \n\t  ")
        assert result.content_type == ContentType.UNKNOWN

    def test_valid_json_object(self):
        detector = FallbackDetector()
        result = detector.detect('{"users": [{"id": 1, "name": "Alice"}]}')
        assert result.content_type == ContentType.JSON
        assert result.confidence == 1.0

    def test_valid_json_array(self):
        detector = FallbackDetector()
        result = detector.detect("[1, 2, 3]")
        assert result.content_type == ContentType.JSON

    def test_invalid_json_starting_with_brace(self):
        detector = FallbackDetector()
        result = detector.detect("{not valid json at all")
        assert result.content_type != ContentType.JSON

    def test_python_code_detection(self):
        detector = FallbackDetector()
        result = detector.detect("def hello():\n    print('world')\n\nimport os")
        assert result.content_type == ContentType.CODE

    def test_javascript_code_detection(self):
        detector = FallbackDetector()
        result = detector.detect("const x = 5;\nfunction foo() { return x; }")
        assert result.content_type == ContentType.CODE

    def test_rust_code_detection(self):
        detector = FallbackDetector()
        result = detector.detect('fn main() {\n    println!("hello");\n}')
        assert result.content_type == ContentType.CODE

    def test_log_detection(self):
        detector = FallbackDetector()
        result = detector.detect(
            "2025-01-01 ERROR: Database connection failed\n"
            "2025-01-01 WARN: Retrying connection\n"
            "2025-01-01 INFO: Connection restored"
        )
        assert result.content_type == ContentType.LOG

    def test_plain_text_default(self):
        detector = FallbackDetector()
        result = detector.detect("Hello world, this is just plain text with no special patterns.")
        assert result.content_type == ContentType.TEXT
        assert result.confidence == 0.5

    def test_none_content_returns_unknown(self):
        detector = FallbackDetector()
        result = detector.detect(None)  # type: ignore[arg-type]
        assert result.content_type == ContentType.UNKNOWN


# ---------------------------------------------------------------------------
# MagikaDetector.is_available
# ---------------------------------------------------------------------------
class TestMagikaDetectorAvailability:
    def test_is_available_returns_bool(self):
        result = MagikaDetector.is_available()
        assert isinstance(result, bool)

    def test_magika_available_returns_bool(self):
        result = _magika_available()
        assert isinstance(result, bool)


# ---------------------------------------------------------------------------
# get_detector
# ---------------------------------------------------------------------------
class TestGetDetector:
    def test_prefer_magika_false_returns_fallback(self):
        detector = get_detector(prefer_magika=False)
        assert isinstance(detector, FallbackDetector)

    def test_returns_detector_instance(self):
        detector = get_detector()
        assert isinstance(detector, MagikaDetector | FallbackDetector)
