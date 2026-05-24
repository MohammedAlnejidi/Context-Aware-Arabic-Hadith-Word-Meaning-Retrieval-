"""Build a structured lexical inventory from curated hadith meanings and a larger Arabic lexicon."""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from arabic_nlp import normalize_token
from data_loader import LexicalSense, serialize_inventory
from lexical_resources import ArabicMorphologyHelper

BASE_DIR = Path(__file__).resolve().parent.parent
LEGACY_DICTIONARY_PATH = BASE_DIR / "data" / "word_meanings.json"
LEXICON_CSV_PATH = BASE_DIR / "data" / "lexicon_of_the_modern_arabic_language.csv"
OUTPUT_PATH = BASE_DIR / "data" / "lexical_inventory.json"

HEADWORD_SPLIT_PATTERN = re.compile(r"\s*[/،]\s*")
SENSE_MARKER_PATTERN = re.compile(r"[١٢٣٤٥٦٧٨٩]\s*-\s*")
BRACKETED_PATTERN = re.compile(r"\[[^\]]+\]")
QUOTED_PATTERN = re.compile(r'"[^"]*"')
WHITESPACE_PATTERN = re.compile(r"\s+")

CURATED_SENSE_OVERRIDES: dict[str, list[dict[str, object]]] = {
    "أخيك": [
        {
            "meaning": "المسلم القريب منك في الدين والأخوة",
            "priority": 1,
            "domain": "حديث",
            "examples": ["تبسمك في وجه أخيك لك صدقة"],
        },
        {
            "meaning": "الأخ النسبي من العائلة",
            "priority": 2,
            "domain": "قرابة",
            "examples": ["زار أخاه من أبيه وأمه"],
        },
        {
            "meaning": "الصاحب الملازم لك",
            "priority": 3,
            "domain": "استعمال عام",
            "examples": ["كان أخاه في السفر والصحبة"],
        },
    ],
    "يشكر": [
        {
            "meaning": "يعترف بالنعمة والفضل ويحمد صاحب الإحسان ولا ينكر جميله",
            "priority": 1,
            "domain": "أخلاق",
            "examples": ["من لا يشكر الناس لا يشكر الله"],
        },
        {
            "meaning": "يقول كلمات ثناء للمجاملة فقط من غير امتنان حقيقي",
            "priority": 3,
            "domain": "استعمال عام",
            "examples": ["شكره مجاملة لا اعترافا بفضله"],
        },
        {
            "meaning": "يسأل المزيد من المال أو العطاء لنفسه",
            "priority": 4,
            "domain": "استعمال ضعيف",
            "examples": [],
        },
    ],
    "النيات": [
        {
            "meaning": "نية العمل والقصد والعزم",
            "priority": 1,
            "domain": "حديث",
            "examples": ["إنما الأعمال بالنيات"],
        },
        {
            "meaning": "ما يخطر في القلب قبل الفعل",
            "priority": 2,
            "domain": "عام",
            "examples": [],
        },
        {
            "meaning": "الرغبات الشخصية المجردة",
            "priority": 4,
            "domain": "استعمال عام",
            "examples": [],
        },
    ],
    "لسانه": [
        {
            "meaning": "الكلام والقول الصادر من الإنسان",
            "priority": 1,
            "domain": "أخلاق",
            "examples": ["المسلم من سلم المسلمون من لسانه ويده"],
        },
        {
            "meaning": "العضو الحسي في الفم فقط",
            "priority": 3,
            "domain": "جسد",
            "examples": ["جرح لسانه في الطعام"],
        },
        {
            "meaning": "لهجته الخاصة بين الناس",
            "priority": 4,
            "domain": "لغة",
            "examples": ["عرف بلسانه ولهجته"],
        },
    ],
    "يده": [
        {
            "meaning": "الفعل والبطش والتصرف العملي",
            "priority": 1,
            "domain": "أخلاق",
            "examples": ["المسلم من سلم المسلمون من لسانه ويده"],
        },
        {
            "meaning": "الجارحة المعروفة فقط",
            "priority": 3,
            "domain": "جسد",
            "examples": ["أصاب يده جرح"],
        },
        {
            "meaning": "الملك والسلطة السياسية",
            "priority": 4,
            "domain": "مجاز",
            "examples": ["صار الأمر في يده"],
        },
    ],
    "الطهور": [
        {
            "meaning": "النظافة الشرعية ورفع الحدث",
            "priority": 1,
            "domain": "عبادة",
            "examples": ["الطهور شطر الإيمان"],
        },
        {
            "meaning": "جمال الهيئة والثياب",
            "priority": 4,
            "domain": "مظهر",
            "examples": ["اهتم بطهارة ثوبه وهيئته"],
        },
        {
            "meaning": "الابتعاد عن الناس",
            "priority": 5,
            "domain": "استعمال ضعيف",
            "examples": [],
        },
    ],
    "يعنيه": [
        {
            "meaning": "يخصه ويتعلق به ويهمه أمره",
            "priority": 1,
            "domain": "أدب",
            "examples": ["إن من حسن إسلام المرء تركه ما لا يعنيه"],
        },
        {
            "meaning": "يقصده بالكلام أو الفعل مباشرة",
            "priority": 2,
            "domain": "استعمال عام",
            "examples": ["هذا الكلام يعنيه هو"],
        },
        {
            "meaning": "يجلب له منفعة دنيوية خاصة فقط",
            "priority": 4,
            "domain": "استعمال ضعيف",
            "examples": [],
        },
    ],
}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    curated_dictionary = json.loads(LEGACY_DICTIONARY_PATH.read_text(encoding="utf-8"))
    morphology_helper = ArabicMorphologyHelper()

    senses_by_lemma: dict[str, list[LexicalSense]] = defaultdict(list)
    seen: set[tuple[str, str, str]] = set()

    curated_count = _add_curated_hadith_senses(
        senses_by_lemma=senses_by_lemma,
        legacy_dictionary=curated_dictionary,
        morphology_helper=morphology_helper,
        seen=seen,
    )
    lexicon_count = _add_modern_lexicon_senses(
        senses_by_lemma=senses_by_lemma,
        morphology_helper=morphology_helper,
        seen=seen,
    )

    metadata = {
        "schema_version": 2,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "curated_lemma_count": curated_count,
        "lexicon_lemma_count": lexicon_count,
        "total_lemma_count": len(senses_by_lemma),
    }
    payload = serialize_inventory(
        senses_by_lemma=senses_by_lemma,
        metadata=metadata,
        sources=["curated-hadith", "modern-arabic-lexicon"],
    )
    OUTPUT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Built lexical inventory at {OUTPUT_PATH}")
    print(f"Lemmas: {len(senses_by_lemma)}")
    print(f"Curated lemmas: {curated_count}")
    print(f"Modern lexicon lemmas: {lexicon_count}")


def _add_curated_hadith_senses(
    *,
    senses_by_lemma: dict[str, list[LexicalSense]],
    legacy_dictionary: dict[str, object],
    morphology_helper: ArabicMorphologyHelper,
    seen: set[tuple[str, str, str]],
) -> int:
    added_lemmas: set[str] = set()

    for raw_word, raw_meanings in legacy_dictionary.items():
        if not isinstance(raw_word, str) or not isinstance(raw_meanings, list):
            continue

        lemma = _preferred_lemma(raw_word, morphology_helper)
        if not lemma:
            continue
        added_lemmas.add(lemma)

        surface_forms = _build_surface_forms(raw_word, lemma, morphology_helper, allow_expansions=True)
        override_senses = CURATED_SENSE_OVERRIDES.get(raw_word)
        if override_senses:
            iterable = override_senses
        else:
            iterable = [{"meaning": raw_meaning, "priority": index} for index, raw_meaning in enumerate(raw_meanings, start=1)]

        for index, raw_sense in enumerate(iterable, start=1):
            if isinstance(raw_sense, str):
                raw_sense = {"meaning": raw_sense, "priority": index}
            if not isinstance(raw_sense, dict):
                continue

            meaning = normalize_token(str(raw_sense.get("meaning", "")))
            if not meaning:
                continue

            sense = LexicalSense(
                lemma=lemma,
                meaning=meaning,
                source="curated-hadith",
                priority=int(raw_sense.get("priority", index)),
                domain=str(raw_sense.get("domain", "حديث")),
                examples=[str(example) for example in raw_sense.get("examples", []) if str(example).strip()],
                surface_forms=surface_forms,
            )
            _append_sense(senses_by_lemma, sense, seen)

    for raw_word, override_senses in CURATED_SENSE_OVERRIDES.items():
        if raw_word in legacy_dictionary:
            continue

        lemma = _preferred_lemma(raw_word, morphology_helper)
        if not lemma:
            continue
        added_lemmas.add(lemma)
        surface_forms = _build_surface_forms(raw_word, lemma, morphology_helper, allow_expansions=True)

        for index, raw_sense in enumerate(override_senses, start=1):
            meaning = normalize_token(str(raw_sense.get("meaning", "")))
            if not meaning:
                continue

            sense = LexicalSense(
                lemma=lemma,
                meaning=meaning,
                source="curated-hadith",
                priority=int(raw_sense.get("priority", index)),
                domain=str(raw_sense.get("domain", "حديث")),
                examples=[str(example) for example in raw_sense.get("examples", []) if str(example).strip()],
                surface_forms=surface_forms,
            )
            _append_sense(senses_by_lemma, sense, seen)

    return len(added_lemmas)


def _add_modern_lexicon_senses(
    *,
    senses_by_lemma: dict[str, list[LexicalSense]],
    morphology_helper: ArabicMorphologyHelper,
    seen: set[tuple[str, str, str]],
) -> int:
    added_lemmas: set[str] = set()

    with LEXICON_CSV_PATH.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            entry_text = str(row.get("words_meanings", "")).strip()
            if not entry_text:
                continue

            headwords, senses = _extract_headwords_and_senses(entry_text)
            if not headwords or not senses:
                continue

            for headword in headwords[:4]:
                lemma = _preferred_lemma(headword, morphology_helper)
                if not lemma or len(lemma) < 2:
                    continue

                added_lemmas.add(lemma)
                surface_forms = _build_surface_forms(headword, lemma, morphology_helper, allow_expansions=False)
                for index, meaning in enumerate(senses[:3], start=1):
                    normalized_meaning = normalize_token(meaning)
                    if not normalized_meaning or len(normalized_meaning) < 8:
                        continue

                    sense = LexicalSense(
                        lemma=lemma,
                        meaning=normalized_meaning,
                        source="modern-arabic-lexicon",
                        priority=10 + index,
                        domain=_detect_domain(entry_text),
                        examples=[],
                        surface_forms=surface_forms,
                    )
                    _append_sense(senses_by_lemma, sense, seen)

    return len(added_lemmas)


def _extract_headwords_and_senses(entry_text: str) -> tuple[list[str], list[str]]:
    if "[" not in entry_text:
        return [], []

    head_part = entry_text.split("[", 1)[0].strip(" :")
    headwords = [part.strip() for part in HEADWORD_SPLIT_PATTERN.split(head_part) if part.strip()]

    if "]:" in entry_text:
        body = entry_text.split("]:", 1)[1]
    else:
        body = entry_text.split("]", 1)[1]

    body = _clean_lexicon_body(body)
    raw_parts = [part.strip() for part in SENSE_MARKER_PATTERN.split(body) if part.strip()]

    senses: list[str] = []
    for part in raw_parts[:5]:
        candidate = part.split("•", 1)[0].split("°", 1)[0].strip(" .;،:-")
        if len(candidate) >= 8 and _is_useful_lexicon_gloss(candidate):
            senses.append(candidate[:220])

    if not senses and body and _is_useful_lexicon_gloss(body):
        senses.append(body[:220].strip(" .;،:-"))

    return headwords, senses


def _clean_lexicon_body(text: str) -> str:
    text = BRACKETED_PATTERN.sub(" ", text)
    text = QUOTED_PATTERN.sub(" ", text)
    text = text.replace("•", " ").replace("°", " ").replace("⦗", " ").replace("⦘", " ")
    text = WHITESPACE_PATTERN.sub(" ", text)
    return text.strip()


def _preferred_lemma(word: str, morphology_helper: ArabicMorphologyHelper) -> str:
    normalized_word = normalize_token(word)
    if not normalized_word:
        return ""

    analysis = morphology_helper.analyze_word(normalized_word)
    candidate_lemmas = [normalize_token(lemma) for lemma in analysis.lemmas if normalize_token(lemma)]
    if candidate_lemmas:
        return candidate_lemmas[0]
    return normalized_word


def _build_surface_forms(
    word: str,
    lemma: str,
    morphology_helper: ArabicMorphologyHelper,
    *,
    allow_expansions: bool,
) -> list[str]:
    forms = [normalize_token(word), lemma]
    if allow_expansions:
        analysis = morphology_helper.analyze_word(word)
        forms.extend(normalize_token(form) for form in analysis.expanded_forms)

    deduped_forms: list[str] = []
    for form in forms:
        if form and form not in deduped_forms:
            deduped_forms.append(form)
    return deduped_forms


def _detect_domain(entry_text: str) -> str:
    if "(دن)" in entry_text:
        return "دين"
    if "(لغ)" in entry_text:
        return "لغة"
    if "(فق)" in entry_text:
        return "فقه"
    return "معجم عام"


def _is_useful_lexicon_gloss(text: str) -> bool:
    candidate = normalize_token(text)
    if not candidate:
        return False

    blocked_prefixes = (
        "ج ",
        "جج ",
        "مصدر ",
        "اسم منسوب ",
        "اسم مونث ",
        "اسم مؤنث ",
        "صفه مشبهه ",
        "مؤنث ",
        "مذكر ",
        "لغير المصدر",
        "انظر ",
    )
    return not candidate.startswith(blocked_prefixes)


def _append_sense(
    senses_by_lemma: dict[str, list[LexicalSense]],
    sense: LexicalSense,
    seen: set[tuple[str, str, str]],
) -> None:
    key = (sense.lemma, sense.meaning, sense.source)
    if key in seen:
        return
    seen.add(key)
    senses_by_lemma[sense.lemma].append(sense)


if __name__ == "__main__":
    main()
