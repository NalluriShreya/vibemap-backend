"""
Google Gemini AI service.
Handles:
  - Natural language intent extraction from search queries
  - AI vibe score generation for places
  - Review analysis for atmosphere signals
"""
import json
import asyncio
import structlog
import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential
from config import get_settings
from schemas.api import VibeIntent, VibeScoreSchema

logger = structlog.get_logger()
settings = get_settings()

genai.configure(api_key=settings.gemini_api_key)

# Two models with different rate limits on the free tier:
# gemini-2.5-flash: 5 req/min  — used only for intent (1 call per search)
# gemini-2.0-flash: 15 req/min — used for vibe scores (1 call per place)
_intent_model = genai.GenerativeModel("gemini-2.5-flash")
_vibe_model   = genai.GenerativeModel("gemini-2.0-flash")


# ── Intent extraction ─────────────────────────────────────────────────────────

INTENT_SYSTEM_PROMPT = """You are a place recommendation AI. Extract structured vibe preferences from the user's search query.

Return ONLY valid JSON matching this exact schema (no markdown, no explanation):
{
  "noise_level": "quiet|moderate|lively|loud|any",
  "lighting": "natural|warm|bright|dim|any",
  "crowd_density": "low|moderate|high|any",
  "purpose": "string describing primary purpose (2-4 words max)",
  "ambience": ["array", "of", "descriptive", "words"],
  "place_types": ["cafe", "library", "park", "workspace", "restaurant"],
  "indoor_outdoor": "indoor|outdoor|any",
  "time_sensitivity": "morning|afternoon|evening|any",
  "weather_match": "rainy|sunny|any"
}

Examples:
- "quiet cafe for coding" → noise_level: quiet, purpose: coding, place_types: ["cafe"]
- "energetic place to brainstorm" → noise_level: lively, purpose: brainstorming, ambience: ["energetic", "collaborative"]
- "cozy spot for reading when it rains" → noise_level: quiet, weather_match: rainy, ambience: ["cozy", "warm"]
- "outdoor space to relax in the sun" → indoor_outdoor: outdoor, place_types: ["park"], purpose: relaxing, ambience: ["sunny", "peaceful"]
- "peaceful park" → place_types: ["park"], noise_level: quiet, purpose: relaxing, ambience: ["peaceful", "nature"]
- "nearby stationery shop" → place_types: ["stationery"], purpose: shopping for supplies
- "grocery store near me" → place_types: ["supermarket"], purpose: buying groceries
- "pharmacy nearby" → place_types: ["pharmacy"], purpose: buying medicine
- "clothes shop" → place_types: ["clothes"], purpose: shopping for clothes
- "electronics store" → place_types: ["electronics"], purpose: buying electronics

IMPORTANT: For retail/shopping queries, always populate place_types with the specific shop type
(e.g. "stationery", "supermarket", "pharmacy", "bakery", "clothes", "electronics", "hardware", "bookshop", "mall").
Do NOT leave place_types empty for shopping queries.
"""


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
async def extract_intent(query: str) -> VibeIntent:
    """Convert natural language query to structured VibeIntent."""
    try:
        response = await _intent_model.generate_content_async(
            f"{INTENT_SYSTEM_PROMPT}\n\nUser query: {query}"
        )
        raw = response.text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        data = json.loads(raw)
        return VibeIntent(**data)
    except Exception as e:
        logger.warning("Intent extraction failed, using defaults", error=str(e))
        return _keyword_fallback(query)


def _keyword_fallback(query: str) -> VibeIntent:
    """
    Rule-based intent extraction used when Gemini is unavailable.
    Parses the raw query string for keywords to populate place_types
    so that the Overpass OSM search still returns results.
    """
    q = query.lower()

    place_types: list[str] = []
    noise_level = "any"
    indoor_outdoor = "any"
    ambience: list[str] = []
    purpose = "relaxing"

    if any(kw in q for kw in ["cafe", "coffee", "latte", "espresso"]):
        place_types.append("cafe")
    if any(kw in q for kw in ["park", "garden", "outdoor", "outside", "nature", "green", "sun", "relax outside"]):
        place_types.append("park")
        indoor_outdoor = "outdoor"
    if any(kw in q for kw in ["library", "study", "read", "book", "quiet place"]):
        place_types.append("library")
    if any(kw in q for kw in ["restaurant", "food", "eat", "lunch", "dinner", "meal"]):
        place_types.append("restaurant")
    if any(kw in q for kw in ["workspace", "cowork", "work", "code", "laptop", "focus"]):
        place_types.extend(["workspace", "cafe"])
    if any(kw in q for kw in ["bar", "pub", "drink", "beer"]):
        place_types.append("bar")
    if not place_types:
        place_types = ["park", "cafe", "library"]

    if any(kw in q for kw in ["quiet", "peaceful", "silent", "calm"]):
        noise_level = "quiet"
    elif any(kw in q for kw in ["lively", "energetic", "buzzing", "vibrant"]):
        noise_level = "lively"

    for kw in ["peaceful", "cozy", "sunny", "calm", "energetic", "creative", "focused", "social", "nature"]:
        if kw in q:
            ambience.append(kw)

    if any(kw in q for kw in ["relax", "chill", "rest", "unwind"]):
        purpose = "relaxing"
    elif any(kw in q for kw in ["work", "code", "study", "focus"]):
        purpose = "working"
    elif any(kw in q for kw in ["read", "book"]):
        purpose = "reading"
    elif any(kw in q for kw in ["eat", "food", "lunch", "dinner"]):
        purpose = "dining"
    elif any(kw in q for kw in ["meet", "friend", "social", "chat"]):
        purpose = "socializing"

    return VibeIntent(
        purpose=purpose,
        ambience=ambience or [purpose],
        place_types=list(set(place_types)),
        noise_level=noise_level,
        indoor_outdoor=indoor_outdoor,
    )


# ── Vibe score generation ─────────────────────────────────────────────────────

VIBE_SCORE_PROMPT = """You are a place atmosphere analyst. Generate vibe scores for a place based on its metadata.

Return ONLY valid JSON (no markdown, no explanation):
{
  "focus_score": 0-100,
  "calmness_score": 0-100,
  "social_score": 0-100,
  "creativity_score": 0-100,
  "introvert_score": 0-100,
  "energy_score": 0-100,
  "noise_level": "quiet|moderate|lively|loud",
  "lighting": "natural|warm|bright|dim|mixed",
  "crowd_density": "low|moderate|high",
  "best_for": ["list", "of", "use", "cases"],
  "worst_for": ["list", "of", "poor", "use", "cases"],
  "ai_summary": "2-3 sentence atmosphere description"
}

Scoring guide:
- focus_score: high if quiet, good wifi, desk seating; low if noisy/crowded
- calmness_score: high for peaceful places; low for busy/loud
- social_score: high for bars, group spots; low for study halls
- creativity_score: high for art cafes, coworking, inspiring décor
- introvert_score: high for quiet corners, private seating; low for open noisy spaces
- energy_score: high for lively venues; low for serene quiet spaces
"""


async def generate_vibe_scores(
    place_name: str,
    place_type: str,
    tags: list[str],
    description: str = "",
    amenities: list[str] = [],
) -> VibeScoreSchema:
    """
    Generate vibe scores for a place.
    Uses rule-based fallback immediately — only calls Gemini if the
    place type is not in the defaults dict, to stay within rate limits.
    Gemini is called with a small delay to avoid 429s when scoring
    multiple places in one search.
    """
    # Use rule-based scores for well-known types — saves Gemini quota
    # and is fast enough for common place types
    if place_type in ("cafe", "library", "park", "restaurant", "bar", "workspace",
                      "shop", "stationery", "supermarket", "pharmacy", "bakery",
                      "clothes", "electronics", "hardware", "bookshop", "mall"):
        return _default_vibe_scores(place_type)

    # Unknown/unusual place type — ask Gemini, but with rate limit protection
    try:
        await asyncio.sleep(1)  # 1s gap between vibe score calls
        return await _gemini_vibe_scores(place_name, place_type, tags, description, amenities)
    except Exception as e:
        logger.warning("Vibe score generation failed", error=str(e), place=place_name)
        return _default_vibe_scores(place_type)


@retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=2, min=5, max=30))
async def _gemini_vibe_scores(
    place_name: str,
    place_type: str,
    tags: list[str],
    description: str,
    amenities: list[str],
) -> VibeScoreSchema:
    """Internal — calls Gemini for vibe scores on unknown place types."""
    prompt = f"""{VIBE_SCORE_PROMPT}

Place: {place_name}
Type: {place_type}
Tags: {", ".join(tags)}
Amenities: {", ".join(amenities)}
Description: {description or "Not provided"}
"""
    response = await _vibe_model.generate_content_async(prompt)
    raw = response.text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    data = json.loads(raw)
    return VibeScoreSchema(**data)


def _default_vibe_scores(place_type: str) -> VibeScoreSchema:
    """Rule-based vibe scores by place type. Fast, no API calls."""
    defaults = {
        "cafe": VibeScoreSchema(
            focus_score=65, calmness_score=60, social_score=55, creativity_score=70,
            introvert_score=60, energy_score=50, noise_level="moderate",
            lighting="warm", crowd_density="moderate",
            best_for=["coffee", "casual work", "friends"],
            worst_for=["deep focus", "privacy"],
            ai_summary="A typical cafe with a warm atmosphere. Good for casual work and social coffee."
        ),
        "library": VibeScoreSchema(
            focus_score=95, calmness_score=90, social_score=20, creativity_score=60,
            introvert_score=95, energy_score=15, noise_level="quiet",
            lighting="bright", crowd_density="low",
            best_for=["deep work", "studying", "reading", "introverts"],
            worst_for=["group discussions", "calls", "social meetups"],
            ai_summary="A quiet, focused environment ideal for deep work and reading."
        ),
        "park": VibeScoreSchema(
            focus_score=50, calmness_score=80, social_score=60, creativity_score=75,
            introvert_score=70, energy_score=60, noise_level="moderate",
            lighting="natural", crowd_density="low",
            best_for=["relaxation", "light work", "nature walks", "picnics"],
            worst_for=["rainy days", "laptop work", "calls"],
            ai_summary="An outdoor green space with natural lighting and fresh air."
        ),
        "restaurant": VibeScoreSchema(
            focus_score=30, calmness_score=45, social_score=80, creativity_score=40,
            introvert_score=30, energy_score=70, noise_level="lively",
            lighting="warm", crowd_density="moderate",
            best_for=["dining", "socializing", "celebrations"],
            worst_for=["focused work", "quiet reading"],
            ai_summary="A lively dining space great for social meals and group gatherings."
        ),
        "bar": VibeScoreSchema(
            focus_score=15, calmness_score=25, social_score=90, creativity_score=50,
            introvert_score=15, energy_score=90, noise_level="loud",
            lighting="dim", crowd_density="high",
            best_for=["socializing", "nightlife", "group meetups"],
            worst_for=["work", "reading", "introverts"],
            ai_summary="A lively bar with high energy, perfect for social evenings."
        ),
        "workspace": VibeScoreSchema(
            focus_score=85, calmness_score=70, social_score=40, creativity_score=75,
            introvert_score=75, energy_score=55, noise_level="moderate",
            lighting="bright", crowd_density="low",
            best_for=["deep work", "coding", "meetings", "focused tasks"],
            worst_for=["casual hangouts", "relaxation"],
            ai_summary="A productive coworking space designed for focus and creativity."
        ),
        # Retail / shopping
        "shop": VibeScoreSchema(
            focus_score=40, calmness_score=40, social_score=50, creativity_score=30,
            introvert_score=40, energy_score=55, noise_level="moderate",
            lighting="bright", crowd_density="moderate",
            best_for=["shopping", "errands", "buying supplies"],
            worst_for=["relaxing", "focused work"],
            ai_summary="A general retail store for everyday shopping needs."
        ),
        "stationery": VibeScoreSchema(
            focus_score=50, calmness_score=55, social_score=30, creativity_score=65,
            introvert_score=55, energy_score=40, noise_level="quiet",
            lighting="bright", crowd_density="low",
            best_for=["buying office supplies", "stationery", "art materials"],
            worst_for=["dining", "socializing"],
            ai_summary="A stationery or office supplies shop — calm and well-organised."
        ),
        "supermarket": VibeScoreSchema(
            focus_score=30, calmness_score=35, social_score=40, creativity_score=20,
            introvert_score=35, energy_score=60, noise_level="moderate",
            lighting="bright", crowd_density="high",
            best_for=["groceries", "quick errands"],
            worst_for=["relaxing", "focused work"],
            ai_summary="A busy supermarket — practical for grocery runs."
        ),
        "pharmacy": VibeScoreSchema(
            focus_score=40, calmness_score=50, social_score=25, creativity_score=20,
            introvert_score=55, energy_score=35, noise_level="quiet",
            lighting="bright", crowd_density="low",
            best_for=["medicine", "health products"],
            worst_for=["socializing", "relaxing"],
            ai_summary="A pharmacy for health and medical supplies."
        ),
        "bakery": VibeScoreSchema(
            focus_score=45, calmness_score=60, social_score=45, creativity_score=55,
            introvert_score=55, energy_score=45, noise_level="quiet",
            lighting="warm", crowd_density="low",
            best_for=["fresh bread", "pastries", "quick bite"],
            worst_for=["long stays", "work"],
            ai_summary="A warm, fragrant bakery — great for picking up fresh baked goods."
        ),
        "bookshop": VibeScoreSchema(
            focus_score=70, calmness_score=75, social_score=25, creativity_score=80,
            introvert_score=85, energy_score=30, noise_level="quiet",
            lighting="warm", crowd_density="low",
            best_for=["browsing books", "reading", "introverts"],
            worst_for=["loud groups", "socializing"],
            ai_summary="A quiet, inspiring bookshop perfect for book lovers."
        ),
        "mall": VibeScoreSchema(
            focus_score=25, calmness_score=25, social_score=75, creativity_score=35,
            introvert_score=20, energy_score=80, noise_level="lively",
            lighting="bright", crowd_density="high",
            best_for=["shopping", "socializing", "entertainment"],
            worst_for=["focused work", "quiet time"],
            ai_summary="A busy shopping mall with lots of stores, food, and crowds."
        ),
    }
    return defaults.get(place_type, VibeScoreSchema(
        focus_score=50, calmness_score=50, social_score=50, creativity_score=50,
        introvert_score=50, energy_score=50, noise_level="moderate",
        lighting="mixed", crowd_density="moderate",
        best_for=[], worst_for=[],
        ai_summary="A versatile space with a balanced atmosphere."
    ))


# ── Vibe match scoring ────────────────────────────────────────────────────────

def compute_vibe_match(intent: VibeIntent, vibe: VibeScoreSchema) -> float:
    """
    Compute 0-100 compatibility score between user intent and place vibe.
    Uses weighted scoring across multiple dimensions.
    """
    score = 0.0
    weights = 0.0

    # Noise level match
    noise_map = {"quiet": 15, "moderate": 50, "lively": 75, "loud": 90}
    intent_noise_map = {"quiet": 15, "moderate": 50, "lively": 75, "loud": 90, "any": -1}
    if intent.noise_level != "any":
        target = intent_noise_map[intent.noise_level]
        actual = noise_map.get(vibe.noise_level, 50)
        noise_score = max(0, 100 - abs(target - actual) * 2)
        score += noise_score * 0.25
        weights += 0.25

    # Purpose-based scoring
    purpose = intent.purpose.lower()
    if any(kw in purpose for kw in ["code", "work", "focus", "study", "deep"]):
        score += vibe.focus_score * 0.30
        score += vibe.calmness_score * 0.15
        weights += 0.45
    elif any(kw in purpose for kw in ["social", "friend", "group", "meet", "chat"]):
        score += vibe.social_score * 0.35
        score += vibe.energy_score * 0.15
        weights += 0.50
    elif any(kw in purpose for kw in ["relax", "chill", "rest", "peaceful", "calm"]):
        score += vibe.calmness_score * 0.35
        score += vibe.introvert_score * 0.15
        weights += 0.50
    elif any(kw in purpose for kw in ["creat", "inspir", "art", "brainstorm"]):
        score += vibe.creativity_score * 0.35
        score += vibe.energy_score * 0.15
        weights += 0.50
    elif any(kw in purpose for kw in ["din", "eat", "food", "lunch", "dinner"]):
        score += vibe.social_score * 0.30
        score += vibe.energy_score * 0.20
        weights += 0.50
    elif any(kw in purpose for kw in ["shop", "buy", "purchas", "supplies", "supply", "errand"]):
        # For shopping queries just use a flat high score — any nearby shop is relevant
        score += 80 * 0.60
        weights += 0.60
    else:
        score += (vibe.focus_score + vibe.calmness_score + vibe.social_score) / 3 * 0.30
        weights += 0.30

    # Introvert flag
    if any(kw in purpose for kw in ["introvert", "quiet", "alone", "solo"]):
        score += vibe.introvert_score * 0.20
        weights += 0.20

    if weights > 0:
        return min(100, (score / weights))
    return 50.0