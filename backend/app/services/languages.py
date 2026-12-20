from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class LanguageSpec:
    canonical_name: str
    gemma_code: str
    hy_mt_en_name: str
    hy_mt_zh_name: str
    family_code: str


LANGUAGE_SPECS: Tuple[LanguageSpec, ...] = (
    LanguageSpec("English", "en", "English", "英语", "en"),
    LanguageSpec("Simplified Chinese", "zh", "Chinese", "中文", "zh-Hans"),
    LanguageSpec("Traditional Chinese", "zh-TW", "Traditional Chinese", "繁体中文", "zh-Hant"),
    LanguageSpec("Spanish", "es", "Spanish", "西班牙语", "es"),
    LanguageSpec("French", "fr", "French", "法语", "fr"),
    LanguageSpec("German", "de", "German", "德语", "de"),
    LanguageSpec("Japanese", "ja", "Japanese", "日语", "ja"),
    LanguageSpec("Korean", "ko", "Korean", "韩语", "ko"),
    LanguageSpec("Russian", "ru", "Russian", "俄语", "ru"),
    LanguageSpec("Italian", "it", "Italian", "意大利语", "it"),
    LanguageSpec("Portuguese", "pt", "Portuguese", "葡萄牙语", "pt"),
    LanguageSpec("Arabic", "ar", "Arabic", "阿拉伯语", "ar"),
    LanguageSpec("Dutch", "nl", "Dutch", "荷兰语", "nl"),
    LanguageSpec("Polish", "pl", "Polish", "波兰语", "pl"),
    LanguageSpec("Turkish", "tr", "Turkish", "土耳其语", "tr"),
    LanguageSpec("Vietnamese", "vi", "Vietnamese", "越南语", "vi"),
    LanguageSpec("Thai", "th", "Thai", "泰语", "th"),
    LanguageSpec("Indonesian", "id", "Indonesian", "印度尼西亚语", "id"),
    LanguageSpec("Malay", "ms", "Malay", "马来语", "ms"),
    LanguageSpec("Hindi", "hi", "Hindi", "印地语", "hi"),
    LanguageSpec("Ukrainian", "uk", "Ukrainian", "乌克兰语", "uk"),
    LanguageSpec("Czech", "cs", "Czech", "捷克语", "cs"),
    LanguageSpec("Swedish", "sv", "Swedish", "瑞典语", "sv"),
    LanguageSpec("Danish", "da", "Danish", "丹麦语", "da"),
    LanguageSpec("Norwegian", "no", "Norwegian", "挪威语", "no"),
    LanguageSpec("Finnish", "fi", "Finnish", "芬兰语", "fi"),
    LanguageSpec("Greek", "el", "Greek", "希腊语", "el"),
    LanguageSpec("Hebrew", "he", "Hebrew", "希伯来语", "he"),
    LanguageSpec("Persian", "fa", "Persian", "波斯语", "fa"),
    LanguageSpec("Urdu", "ur", "Urdu", "乌尔都语", "ur"),
    LanguageSpec("Bengali", "bn", "Bengali", "孟加拉语", "bn"),
    LanguageSpec("Tamil", "ta", "Tamil", "泰米尔语", "ta"),
    LanguageSpec("Telugu", "te", "Telugu", "泰卢固语", "te"),
    LanguageSpec("Gujarati", "gu", "Gujarati", "古吉拉特语", "gu"),
    LanguageSpec("Marathi", "mr", "Marathi", "马拉地语", "mr"),
    LanguageSpec("Romanian", "ro", "Romanian", "罗马尼亚语", "ro"),
    LanguageSpec("Hungarian", "hu", "Hungarian", "匈牙利语", "hu"),
    LanguageSpec("Filipino", "tl", "Filipino", "菲律宾语", "tl"),
    LanguageSpec("Khmer", "km", "Khmer", "高棉语", "km"),
    LanguageSpec("Burmese", "my", "Burmese", "缅甸语", "my"),
    LanguageSpec("Cantonese", "yue", "Cantonese", "粤语", "yue"),
)

_BY_LOOKUP_KEY: Dict[str, LanguageSpec] = {}
for _spec in LANGUAGE_SPECS:
    for _alias in (
        _spec.canonical_name,
        _spec.gemma_code,
        _spec.hy_mt_en_name,
        _spec.hy_mt_zh_name,
        _spec.family_code,
    ):
        _BY_LOOKUP_KEY[_alias.strip().lower()] = _spec

_EXTRA_ALIASES: Dict[str, str] = {
    "chinese": "simplified chinese",
    "chinese (simplified)": "simplified chinese",
    "zh-cn": "simplified chinese",
    "zh_cn": "simplified chinese",
    "zh-sg": "simplified chinese",
    "简体中文": "simplified chinese",
    "chinese (traditional)": "traditional chinese",
    "zh-hk": "traditional chinese",
    "zh_tw": "traditional chinese",
    "zh-hant": "traditional chinese",
    "繁體中文": "traditional chinese",
    "en-us": "english",
    "en-gb": "english",
    "pt-br": "portuguese",
    "pt-pt": "portuguese",
    "es-es": "spanish",
    "es-419": "spanish",
    "tagalog": "filipino",
    "印尼语": "indonesian",
}

_TRADITIONAL_HAN_CHARS = frozenset(
    "這們為與學體國對說會經過發現實種樣點開關東車長門間問問題語書寫讀聽見觀覺應當無從頭發動業務機電網際資"
)
_SIMPLIFIED_HAN_CHARS = frozenset(
    "这们为与学体国对说会经过发现实种样点开关东车长门间问问题语书写读听见观觉应当无从头发动物务机电际资"
)
_UKRAINIAN_CHARS = frozenset("іїєґІЇЄҐ")
_PERSIAN_CHARS = frozenset("پچژگک")
_URDU_CHARS = frozenset("ٹڈڑےںھ")
_VIETNAMESE_DIACRITICS = frozenset("ăâđêôơưĂÂĐÊÔƠƯảẩẫậắằẳẵặẻẽếềểễệỉĩỏốồổỗộớờởỡợủũứừửữựỳỷỹỵ")
_TURKISH_CHARS = frozenset("ğışĞİŞ")

_LATIN_STOPWORDS: Dict[str, frozenset[str]] = {
    "en": frozenset(
        {"the", "and", "of", "to", "in", "that", "is", "for", "with", "as", "are", "on", "this", "from", "by", "be", "which", "or", "an", "can", "we"}
    ),
    "de": frozenset(
        {"der", "die", "das", "und", "in", "den", "von", "zu", "mit", "sich", "auf", "für", "ist", "im", "dem", "nicht", "ein", "eine", "als", "auch", "werden"}
    ),
    "fr": frozenset(
        {"le", "la", "les", "de", "des", "du", "un", "une", "et", "est", "en", "dans", "que", "qui", "pour", "sur", "par", "plus", "pas", "avec", "sont"}
    ),
    "es": frozenset(
        {"el", "la", "los", "las", "de", "del", "que", "en", "un", "una", "por", "con", "no", "para", "como", "más", "pero", "sus", "este", "entre", "son"}
    ),
    "it": frozenset(
        {"il", "lo", "la", "gli", "le", "di", "del", "della", "che", "in", "un", "una", "per", "con", "non", "sono", "come", "più", "questo", "anche", "nel"}
    ),
    "pt": frozenset(
        {"o", "os", "as", "de", "do", "da", "dos", "das", "que", "em", "um", "uma", "para", "com", "não", "por", "mais", "como", "mas", "são", "pelo"}
    ),
    "nl": frozenset(
        {"de", "het", "een", "van", "en", "in", "op", "dat", "voor", "met", "zijn", "niet", "aan", "ook", "als", "naar", "wordt", "door", "deze", "bij"}
    ),
    "pl": frozenset(
        {"w", "i", "na", "z", "do", "nie", "że", "to", "jest", "się", "oraz", "jak", "dla", "od", "po", "przez", "tego", "które", "jako"}
    ),
    "tr": frozenset(
        {"ve", "bir", "bu", "için", "ile", "olarak", "olan", "daha", "gibi", "kadar", "sonra", "ancak", "üzerine", "tarafından", "değil"}
    ),
    "vi": frozenset(
        {"của", "và", "các", "trong", "cho", "với", "được", "những", "một", "không", "người", "này", "như", "từ", "trên", "theo"}
    ),
    "id": frozenset(
        {"yang", "dan", "di", "ini", "untuk", "dengan", "dari", "pada", "tidak", "dalam", "adalah", "akan", "oleh", "atau", "dapat", "sebagai"}
    ),
    "sv": frozenset(
        {"och", "att", "det", "som", "en", "på", "är", "för", "av", "med", "till", "den", "inte", "har", "från", "om", "kan"}
    ),
    "cs": frozenset(
        {"a", "v", "na", "se", "že", "je", "s", "z", "do", "pro", "jako", "které", "jsou", "nebo", "ale", "při"}
    ),
    "ro": frozenset(
        {"și", "în", "de", "la", "cu", "pe", "pentru", "un", "o", "din", "care", "este", "sunt", "mai", "ca", "nu"}
    ),
}

_WORD_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


@lru_cache(maxsize=512)
def resolve_language(label: str) -> LanguageSpec:
    cleaned = label.strip()
    lowered = cleaned.lower()
    if lowered in _EXTRA_ALIASES:
        lowered = _EXTRA_ALIASES[lowered]
    spec = _BY_LOOKUP_KEY.get(lowered)
    if spec is not None:
        return spec

    code = lowered.split("-")[0] if len(lowered) <= 8 else "en"
    return LanguageSpec(
        canonical_name=cleaned,
        gemma_code=code,
        hy_mt_en_name=cleaned,
        hy_mt_zh_name=cleaned,
        family_code=lowered,
    )


def detect_source_language(
    text: str, fallback: str = "en", exclude_code: Optional[str] = None
) -> LanguageSpec:
    if not text or not text.strip():
        return resolve_language(fallback)

    hangul = 0
    kana = 0
    han = 0
    cyrillic = 0
    arabic = 0
    devanagari = 0
    thai = 0
    hebrew = 0
    greek = 0
    bengali = 0
    tamil = 0
    telugu = 0
    gujarati = 0
    khmer = 0
    myanmar = 0
    latin = 0

    for ch in text:
        cp = ord(ch)
        if 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF:
            hangul += 1
        elif 0x3040 <= cp <= 0x30FF:
            kana += 1
        elif 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
            han += 1
        elif 0x0400 <= cp <= 0x04FF:
            cyrillic += 1
        elif 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F:
            arabic += 1
        elif 0x0900 <= cp <= 0x097F:
            devanagari += 1
        elif 0x0E00 <= cp <= 0x0E7F:
            thai += 1
        elif 0x0590 <= cp <= 0x05FF:
            hebrew += 1
        elif 0x0370 <= cp <= 0x03FF:
            greek += 1
        elif 0x0980 <= cp <= 0x09FF:
            bengali += 1
        elif 0x0B80 <= cp <= 0x0BFF:
            tamil += 1
        elif 0x0C00 <= cp <= 0x0C7F:
            telugu += 1
        elif 0x0A80 <= cp <= 0x0AFF:
            gujarati += 1
        elif 0x1780 <= cp <= 0x17FF:
            khmer += 1
        elif 0x1000 <= cp <= 0x109F:
            myanmar += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z") or (0x00C0 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF):
            latin += 1

    if kana >= 2 and (kana + han) >= max(latin // 2, 2):
        return resolve_language("ja")
    if hangul >= 2 and hangul >= latin // 2:
        return resolve_language("ko")
    if han >= 2 and han >= latin // 3:
        trad_hits = sum(1 for ch in text if ch in _TRADITIONAL_HAN_CHARS)
        simp_hits = sum(1 for ch in text if ch in _SIMPLIFIED_HAN_CHARS)
        if trad_hits > simp_hits:
            return resolve_language("zh-TW")
        return resolve_language("zh")
    if cyrillic >= 3 and cyrillic >= latin // 2:
        if any(ch in _UKRAINIAN_CHARS for ch in text):
            return resolve_language("uk")
        return resolve_language("ru")
    if arabic >= 3 and arabic >= latin // 2:
        if any(ch in _URDU_CHARS for ch in text):
            return resolve_language("ur")
        if any(ch in _PERSIAN_CHARS for ch in text):
            return resolve_language("fa")
        return resolve_language("ar")
    if devanagari >= 3:
        return resolve_language("hi")
    if thai >= 3:
        return resolve_language("th")
    if hebrew >= 3:
        return resolve_language("he")
    if greek >= 5 and greek > latin:
        return resolve_language("el")
    if bengali >= 3:
        return resolve_language("bn")
    if tamil >= 3:
        return resolve_language("ta")
    if telugu >= 3:
        return resolve_language("te")
    if gujarati >= 3:
        return resolve_language("gu")
    if khmer >= 3:
        return resolve_language("km")
    if myanmar >= 3:
        return resolve_language("my")

    if any(ch in _VIETNAMESE_DIACRITICS for ch in text):
        return resolve_language("vi")
    if any(ch in _TURKISH_CHARS for ch in text):
        return resolve_language("tr")

    tokens = [tok.lower() for tok in _WORD_TOKEN_RE.findall(text)]
    if tokens:
        best_code = None
        best_score = 0
        for code, stopwords in _LATIN_STOPWORDS.items():
            if exclude_code and code == exclude_code:
                continue
            score = sum(1 for tok in tokens if tok in stopwords)
            if score > best_score:
                best_score = score
                best_code = code
        if best_code and best_score >= 1:
            return resolve_language(best_code)

    resolved_fallback = resolve_language(fallback)
    if exclude_code and resolved_fallback.gemma_code == exclude_code:
        return resolve_language("en" if exclude_code != "en" else "zh")
    return resolved_fallback


def is_same_language(source: LanguageSpec, target: LanguageSpec) -> bool:
    return source.family_code == target.family_code
