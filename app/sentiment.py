"""
app/sentiment.py
────────────────
Dual-engine sentiment analysis:
  PRIMARY   → Google Gemini 2.5 Flash
  FALLBACK  → VADER + Workplace Lexicon

Features:
  - Soft profanity filter (detect + flag, never block)
  - Language detection (VADER defaults to Neutral for non-English)
  - Multilingual Gemini support (Filipino, Tagalog, Cebuano, Spanish, etc.)
  - Returns language detected by Gemini for storage

Returns: (label, score, engine_name, has_profanity, language)
"""

import os
import json
import re
import logging
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

_GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
print(f"🔑 GEMINI KEY STATUS: {'✅ Loaded ({} chars)'.format(len(_GEMINI_API_KEY)) if _GEMINI_API_KEY else '❌ NOT FOUND — check your .env file'}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 0 — PROFANITY FILTER (soft — detect only, never block)
# ══════════════════════════════════════════════════════════════════════════════

_PROFANITY_PATTERN = re.compile(
    r'\b('
    r'f+u+c+k+(?:ing|er|ed|s)?|sh[i1]+t+(?:ty|ting|ted)?|b[i1]tch(?:es|ing)?|'
    r'a+[s$5]+h+[o0]+l+e+s?|d[i1]ck(?:s|head)?|c+u+n+t+s?|'
    r'bastard(?:s)?|damn(?:it)?|crap(?:py)?|piss(?:ed|ing)?|'
    r'hell(?:hole)?|ass(?:hole|hat|wipe|face)?|motherfucker?|'
    r'bullsh[i1]t|wtf|stfu|gtfo|'
    # Filipino / Tagalog
    r'putang|tangina|putangina|gago|bobo|tanga|ulol|pakyu|leche|'
    r'punyeta|bwisit|kupal|tarantado|'
    # Bisaya / Cebuano
    r'yawa|buang|piste|bilat'
    r')',
    re.IGNORECASE
)

def detect_profanity(text: str) -> bool:
    try:
        found = bool(_PROFANITY_PATTERN.search(text))
        if found:
            print("   ⚠️  PROFANITY FLAG: Strong language detected — flagged for admin, not blocked")
        return found
    except Exception:
        return False


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 0b — LANGUAGE DETECTION (lightweight heuristic for VADER guard)
# ══════════════════════════════════════════════════════════════════════════════

_ENGLISH_FUNCTION_WORDS = frozenset([
    'the','a','an','is','it','in','on','at','to','of','and','or','but','not',
    'was','are','be','been','has','have','had','will','would','can','could',
    'do','does','did','this','that','these','those','my','your','his','her',
    'our','their','its','with','for','from','by','as','so','if','when','than',
    'very','just','also','about','up','out','what','there','we','they','he',
    'she','i','me','you','him','them','us','which','who','how','all','more',
    'some','no','one','two','any','most','other','into','after','over',
])

def _is_likely_english(text: str) -> bool:
    if not text or len(text.strip()) < 8:
        return True
    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    if not words:
        return False
    if len(words) < 5:
        return True
    fn_ratio = sum(1 for w in words if w in _ENGLISH_FUNCTION_WORDS) / len(words)
    return fn_ratio >= 0.12


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — FALLBACK ENGINE: VADER + WORKPLACE LEXICON
# ══════════════════════════════════════════════════════════════════════════════

from nltk.sentiment.vader import SentimentIntensityAnalyzer

_vader = SentimentIntensityAnalyzer()

_workplace_lexicon: dict = {
    'sleeping': -3.8, 'neglect': -3.5, 'theft': -4.0, 'breach': -3.5, 'unsafe': -3.7,
    'negligent': -3.8, 'reckless': -3.8, 'fighting': -4.0, 'drinking': -3.9, 'tardy': -2.4,
    'vandalism': -3.9, 'harassment': -4.0, 'hostile': -4.0, 'abusive': -4.0, 'threat': -3.8,
    'unauthorized': -3.0, 'bribe': -4.0, 'fraud': -4.0, 'corruption': -4.0, 'illegal': -4.0,
    'integrity': 3.8, 'vigilant': 3.5, 'attentive': 3.2, 'reliable': 3.4, 'honest': 3.5,
    'micromanagement': -3.6, 'favoritism': -3.5, 'nepotism': -3.8, 'incompetent': -3.7,
    'disrespectful': -3.4, 'unprofessional': -3.5, 'dismissive': -3.3, 'ignored': -3.2,
    'clueless': -3.3, 'arrogant': -3.0, 'hypocrite': -3.5, 'unresponsive': -3.0,
    'supportive': 3.8, 'empowering': 3.9, 'approachable': 3.5, 'transparent': 3.4,
    'visionary': 3.6, 'trustworthy': 3.8, 'empathetic': 3.7, 'inspiring': 3.8,
    'mentorship': 3.5, 'guidance': 3.0, 'appreciation': 3.6,
    'overworked': -3.5, 'burnout': -4.0, 'exhausted': -3.2, 'unrealistic': -3.2,
    'understaffed': -3.2, 'drowning': -3.5, 'underpaid': -3.4, 'exploitation': -3.9,
    'stressful': -2.8, 'stagnant': -3.0, 'flexible': 3.7, 'balanced': 3.5,
    'sustainable': 3.2, 'rewarding': 3.6, 'equity': 3.5, 'overwhelmed': -3.2,
    'broken': -3.0, 'malfunction': -2.8, 'dirty': -2.5, 'noisy': -2.0,
    'outdated': -2.3, 'inefficient': -3.0, 'chaotic': -3.4, 'cluttered': -2.0,
    'renovated': 3.0, 'clean': 3.2, 'modern': 2.5, 'ergonomic': 3.0,
    'organized': 2.8, 'productive': 3.1, 'seamless': 3.5, 'stable': 3.0,
    'toxic': -4.0, 'bullying': -4.0, 'discrimination': -4.0, 'gossip': -2.8,
    'inclusive': 3.8, 'collaborative': 3.5, 'belonging': 3.6, 'welcoming': 3.4,
    'backstabbing': -3.8, 'alienated': -3.2, 'cliquey': -2.5,
    'promotion': 3.0, 'growth': 3.2, 'opportunity': 3.0, 'training': 2.8,
    'impactful': 3.5, 'valuable': 3.2, 'valued': 3.7, 'recognition': 3.0,
    'salary': -0.5, 'compensation': -0.5, 'wage': -0.5,
}

for _w in ['poor','terrible','awful','horrible','lacking','failure','worst','bad']:
    _workplace_lexicon[_w] = -3.0
for _w in ['excellent','amazing','wonderful','perfect','superb','best','great']:
    _workplace_lexicon[_w] = 3.0

_vader.lexicon.update(_workplace_lexicon)

_PHRASE_OVERRIDES: dict = {
    "not high enough":        -0.75, "not enough":             -0.70,
    "too low":                -0.75, "salary is low":          -0.80,
    "salary increase is not": -0.80, "pay is not":             -0.75,
    "not fair":               -0.72, "keeps on sleeping":      -0.90,
    "sleeping on the job":    -0.95, "sleeping sometimes":     -0.85,
    "not doing work":         -0.80, "clueless management":    -0.80,
    "quit my job":            -0.90, "looking for another job":-0.75,
    "not worth the effort":   -0.70, "toxic environment":      -0.90,
    "unfair treatment":       -0.85, "safety hazard":          -0.90,
    "no communication":       -0.70, "love working here":       0.90,
    "best company":            0.95, "highly recommended":      0.90,
    "great culture":           0.85, "supportive boss":         0.85,
    "excellent benefits":      0.80,
}


def _vader_analyze(text: str) -> tuple:
    if not _is_likely_english(text):
        print("   🌐 LANG DETECT: Non-English — VADER skipped, defaulting to Neutral")
        return "Neutral", 0.0

    t = text.lower()
    for phrase, score in _PHRASE_OVERRIDES.items():
        if phrase in t:
            return ("Positive" if score > 0 else "Negative"), round(score, 4)

    scores   = _vader.polarity_scores(text)
    compound = scores["compound"]
    if compound >= 0.05:   label = "Positive"
    elif compound <= -0.05: label = "Negative"
    else:                   label = "Neutral"
    return label, round(compound, 4)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — PRIMARY ENGINE: GOOGLE GEMINI 2.5 Flash
# ══════════════════════════════════════════════════════════════════════════════

try:
    from google import genai
    _GENAI_AVAILABLE = True
except ImportError:
    _GENAI_AVAILABLE = False
    print("⚠️  google-genai not installed. Run: pip install google-genai")


def _get_gemini_client():
    if not _GENAI_AVAILABLE:
        raise RuntimeError("google-genai package is not installed.")
    if not _GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")
    return genai.Client(api_key=_GEMINI_API_KEY)


_GEMINI_SYSTEM_PROMPT = """
You are an expert workplace sentiment analysis AI. Analyze employee feedback
and classify its sentiment considering full context and meaning.

MULTILINGUAL SUPPORT:
- You support all languages including Filipino, Tagalog, Cebuano, Spanish, and others.
- Analyze the sentiment based on the full meaning regardless of language used.
- If the feedback mixes languages (e.g. Taglish), analyze the combined meaning.

CLASSIFICATION RULES:
- Positive: Expresses satisfaction, praise, appreciation, or constructive optimism.
- Negative: Expresses dissatisfaction, complaints, frustration, criticism, or concerns.
  Includes salary, workload, management, safety, or fairness complaints even if indirect.
- Neutral: Purely factual or perfectly balanced with no clear lean.

NUANCE RULES:
- "Salary increase is not high enough" = Negative.
- "The pay could be better" = Negative (indirect complaint).
- Sarcasm like "great, another pointless meeting" = Negative.
- Reporting misconduct (theft, harassment, sleeping on duty) = Negative.
- A complaint with a hopeful ending still leans Negative.
- Profanity does NOT change classification — analyze the underlying meaning.
  "This is absolute BS, I'm exhausted" = Negative (valid burnout complaint).

OUTPUT FORMAT — respond ONLY with valid JSON, nothing else:
{
  "label": "Positive" | "Neutral" | "Negative",
  "confidence": <float between 0.0 and 1.0>,
  "reason": "<one short sentence explaining the classification>",
  "language": "<detected language e.g. English, Filipino, Tagalog, Cebuano, Spanish, Mixed>"
}
""".strip()


def _gemini_analyze(text: str) -> tuple:
    client   = _get_gemini_client()
    prompt   = f"{_GEMINI_SYSTEM_PROMPT}\n\nEmployee Feedback:\n\"\"\"\n{text.strip()}\n\"\"\""
    response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)

    raw_text = re.sub(r"^```(?:json)?\s*", "", response.text.strip())
    raw_text = re.sub(r"\s*```$", "", raw_text).strip()

    parsed     = json.loads(raw_text)
    label      = parsed.get("label",      "Neutral")
    confidence = max(0.0, min(1.0, float(parsed.get("confidence", 0.5))))
    reason     = parsed.get("reason",     "")
    language   = parsed.get("language",   "English")

    if label not in {"Positive", "Neutral", "Negative"}:
        label = "Neutral"

    print(f"   GEMINI REASON   : {reason}")
    print(f"   GEMINI LANGUAGE : {language}")

    # ── Returns 3 values now — label, score, AND language ────────────────────
    return label, round(confidence, 4), language


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — PUBLIC API
# Returns 5 values: (label, score, engine_name, has_profanity, language)
# ══════════════════════════════════════════════════════════════════════════════

def analyze_sentiment(text: str) -> tuple:
    """
    Returns:
        (label, score, engine_name, has_profanity, language)
        label         → "Positive" | "Neutral" | "Negative"
        score         → Gemini: confidence [0–1] | VADER: compound [−1 to 1]
        engine_name   → "Gemini" | "VADER (fallback)"
        has_profanity → bool (soft flag — never blocks)
        language      → detected language string
    """
    if not text or not text.strip():
        return "Neutral", 0.0, "VADER (fallback)", False, "English"

    has_profanity = detect_profanity(text)

    # ── Try Gemini first ──────────────────────────────────────────────────────
    if _GEMINI_API_KEY and _GENAI_AVAILABLE:
        try:
            label, score, language = _gemini_analyze(text)
            print(f"🤖 NLP ENGINE : Gemini | {label} (confidence={score}) | lang={language} | profanity={has_profanity}")
            return label, score, "Gemini", has_profanity, language

        except RuntimeError as e:
            print(f"⚠️  Gemini config error: {e} — switching to VADER.")
        except Exception as e:
            print(f"⚠️  Gemini FAILED ({type(e).__name__}): {e} — switching to VADER.")

    # ── Fallback: VADER ───────────────────────────────────────────────────────
    label, score = _vader_analyze(text)
    language     = "English" if _is_likely_english(text) else "Non-English"
    print(f"🤖 NLP ENGINE : VADER (fallback) | {label} (compound={score}) | lang={language} | profanity={has_profanity}")
    return label, score, "VADER (fallback)", has_profanity, language