import json
import logging

import google.generativeai as genai

from config import get_settings
from schemas import ResearchResponse

logger = logging.getLogger(__name__)
settings = get_settings()

MODELS_TO_TRY = ["gemini-2.5-flash", "gemini-1.5-flash", "gemini-2.0-flash"]

FORMAT_INSTRUCTIONS = {
    "summary":   "Write a comprehensive paragraph summary (200-300 words)",
    "keypoints": "Write a focused summary (100-150 words)",
    "eli5":      "Explain everything as simply as possible, like explaining to a 10-year-old",
    "report":    "Write a detailed professional report (400-500 words) with sections",
    "tweet":     "Format as 5 tweets in a thread, each under 280 characters, numbered 1/5 to 5/5",
}

RESPONSE_SCHEMA = """{
  "summary": "detailed summary here",
  "keyPoints": ["point 1", "point 2", "point 3", "point 4", "point 5"],
  "pros": ["pro 1", "pro 2", "pro 3"],
  "cons": ["con 1", "con 2", "con 3"],
  "followUpQuestions": ["question 1?", "question 2?", "question 3?"],
  "sources": [
    {"name": "source1.com", "confidence": 95, "note": "Notes about reliability"},
    {"name": "source2.com", "confidence": 88, "note": "Notes about reliability"}
  ],
  "accuracyScore": 84,
  "conflictNote": "Note any conflicting information or empty string",
  "voiceSummary": "A 60-second spoken version in friendly conversational language"
}"""


def build_prompt(topic: str, context: str, domain_names: list[str], fmt: str) -> str:
    sources_example = "\n    ".join(
        f'{{"name": "{d}", "confidence": 90, "note": "Primary source"}}'
        for d in domain_names[:2]
    ) or '"name": "Source", "confidence": 80, "note": "General reference"'

    return f"""You are an expert AI research assistant. Your goal is to provide the most accurate, comprehensive, and perfect answer to the user's research topic.

THE USER REQUESTED RESEARCH ON TOPIC: "{topic}"

LIVE SCRAPED CONTEXT FROM WEBSITES:
{context}

INSTRUCTIONS:
1. Synthesize the provided LIVE SCRAPED CONTEXT.
2. If the scraped context is missing critical details, incomplete, or inaccurate, SUPPLEMENT IT with your broad general knowledge to ensure the user gets a perfect, comprehensive answer.
3. Be objective, factual, and highly accurate.
4. Ensure the summary directly answers the implicit or explicit question in the topic.

IMPORTANT: Respond ONLY with valid JSON. No markdown, no backticks, no extra text.

Format instructions for "summary" field: {FORMAT_INSTRUCTIONS.get(fmt, FORMAT_INSTRUCTIONS["summary"])}

Return exactly this JSON structure:
{RESPONSE_SCHEMA}"""


async def run_gemini(topic: str, context: str, domain_names: list[str], fmt: str) -> dict:
    """Try Gemini models in order. Returns parsed JSON dict or raises."""
    genai.configure(api_key=settings.gemini_api_key)
    prompt = build_prompt(topic, context, domain_names, fmt)
    last_err = ""

    for model_name in MODELS_TO_TRY:
        try:
            logger.info(f"Trying model: {model_name}")
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(temperature=0.7),
            )
            raw_text = response.text.replace("```json", "").replace("```", "").strip()
            parsed = json.loads(raw_text)
            if "sources" not in parsed:
                parsed["sources"] = []
            return parsed
        except Exception as e:
            logger.warning(f"Model {model_name} failed: {e}")
            last_err = str(e)

    raise RuntimeError(f"All Gemini models failed. Last error: {last_err}")
