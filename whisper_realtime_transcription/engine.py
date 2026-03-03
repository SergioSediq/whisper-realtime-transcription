from __future__ import annotations

from typing import Dict, Optional


def resolve_model_name(model_key: str) -> str:
    """Map a simple size key to a full Whisper model identifier."""
    mapping = {
        "tiny": "openai/whisper-tiny",
        "base": "openai/whisper-base",
        "small": "openai/whisper-small",
        "medium": "openai/whisper-medium",
        "large": "openai/whisper-large",
    }
    return mapping.get(model_key, "openai/whisper-small")


def get_whisper_languages(processor) -> Dict[str, Optional[str]]:
    """Get supported languages from the Whisper processor/tokenizer."""
    if not hasattr(processor, "tokenizer") or not hasattr(processor.tokenizer, "lang_to_id"):
        # Fallback to basic languages if tokenizer doesn't have lang_to_id
        return {
            "Auto-detect": None,
            "English": "en",
            "Spanish": "es",
            "French": "fr",
            "German": "de",
            "Italian": "it",
            "Portuguese": "pt",
            "Russian": "ru",
            "Japanese": "ja",
            "Korean": "ko",
            "Chinese": "zh",
        }

    # Get languages from the tokenizer
    languages: Dict[str, Optional[str]] = {"Auto-detect": None}

    # Language code to name mapping (common ones)
    lang_names = {
        "en": "English",
        "es": "Spanish",
        "fr": "French",
        "de": "German",
        "it": "Italian",
        "pt": "Portuguese",
        "ru": "Russian",
        "ja": "Japanese",
        "ko": "Korean",
        "zh": "Chinese",
        "nl": "Dutch",
        "tr": "Turkish",
        "pl": "Polish",
        "ar": "Arabic",
        "hi": "Hindi",
        "fi": "Finnish",
        "no": "Norwegian",
        "sv": "Swedish",
        "da": "Danish",
        "el": "Greek",
        "he": "Hebrew",
        "cs": "Czech",
        "hu": "Hungarian",
        "uk": "Ukrainian",
        "th": "Thai",
        "vi": "Vietnamese",
        "id": "Indonesian",
        "ms": "Malay",
        "tl": "Filipino",
        "bn": "Bengali",
        "ta": "Tamil",
        "te": "Telugu",
        "mr": "Marathi",
        "gu": "Gujarati",
        "kn": "Kannada",
        "ml": "Malayalam",
        "pa": "Punjabi",
        "ur": "Urdu",
        "ne": "Nepali",
        "si": "Sinhala",
        "my": "Burmese",
        "km": "Khmer",
        "lo": "Lao",
        "ka": "Georgian",
        "hy": "Armenian",
        "az": "Azerbaijani",
        "kk": "Kazakh",
        "ky": "Kyrgyz",
        "uz": "Uzbek",
        "tg": "Tajik",
        "mn": "Mongolian",
        "bo": "Tibetan",
        "cy": "Welsh",
        "ga": "Irish",
        "gd": "Scottish Gaelic",
        "br": "Breton",
        "eu": "Basque",
        "ca": "Catalan",
        "gl": "Galician",
        "ro": "Romanian",
        "bg": "Bulgarian",
        "hr": "Croatian",
        "sr": "Serbian",
        "bs": "Bosnian",
        "sl": "Slovenian",
        "sk": "Slovak",
        "lt": "Lithuanian",
        "lv": "Latvian",
        "et": "Estonian",
        "mt": "Maltese",
        "is": "Icelandic",
        "fo": "Faroese",
        "sq": "Albanian",
        "mk": "Macedonian",
        "af": "Afrikaans",
        "sw": "Swahili",
        "yo": "Yoruba",
        "ig": "Igbo",
        "ha": "Hausa",
        "am": "Amharic",
        "so": "Somali",
        "mg": "Malagasy",
        "eo": "Esperanto",
        "la": "Latin",
    }

    # Extract language codes from the tokenizer
    for lang_code in processor.tokenizer.lang_to_id.keys():
        lang_name = lang_names.get(lang_code, lang_code.capitalize())
        languages[lang_name] = lang_code

    return languages


def merge_text(text1: str, text2: str) -> str:
    """Merge two texts intelligently, keeping context and avoiding duplicates."""
    if not text1:
        return text2
    if not text2:
        return text1

    words1 = text1.lower().split()
    words2 = text2.lower().split()
    original_words2 = text2.split()

    max_overlap = 0

    for i in range(len(words1)):
        k = 0
        while i + k < len(words1) and k < len(words2) and words1[i + k] == words2[k]:
            k += 1
        if k > max_overlap:
            max_overlap = k

    if max_overlap > 0:
        merged = text1 + " " + " ".join(original_words2[max_overlap:])
    else:
        merged = text1 + " " + text2

    return merged.strip()


__all__ = ["resolve_model_name", "get_whisper_languages", "merge_text"]

