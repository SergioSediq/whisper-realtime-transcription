from types import SimpleNamespace

from whisper_realtime_transcription.engine import get_whisper_languages


def test_get_whisper_languages_basic_mapping():
    fake_tokenizer = SimpleNamespace(lang_to_id={"en": 0, "es": 1, "fr": 2})
    fake_processor = SimpleNamespace(tokenizer=fake_tokenizer)

    langs = get_whisper_languages(fake_processor)

    assert langs["English"] == "en"
    assert langs["Spanish"] == "es"
    assert langs["French"] == "fr"
    assert langs["Auto-detect"] is None

