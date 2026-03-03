from whisper_realtime_transcription.engine import merge_text


def test_merge_text_empty_inputs():
    assert merge_text("", "") == ""
    assert merge_text("hello", "") == "hello"
    assert merge_text("", "world") == "world"


def test_merge_text_with_overlap():
    first = "this is a simple test"
    second = "test of the merge function"
    merged = merge_text(first, second)
    assert merged == "this is a simple test of the merge function"


def test_merge_text_without_overlap():
    first = "hello world"
    second = "goodbye moon"
    merged = merge_text(first, second)
    assert merged == "hello world goodbye moon"

