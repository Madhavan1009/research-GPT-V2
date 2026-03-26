import logging
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.util import get_remote_address
import google.generativeai as genai
from config import get_settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["chat"])
limiter = Limiter(key_func=get_remote_address)
settings = get_settings()

CHAT_MODELS = [
    "gemini-2.5-flash",
    "gemini-1.5-flash",
    "gemini-2.0-flash",
]


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500, strip_whitespace=True)
    context: str = Field(default="", max_length=4000)
    topic: str = Field(default="", max_length=300)


class ChatResponse(BaseModel):
    answer: str


@router.post("/chat", response_model=ChatResponse)
@limiter.limit("20/minute")
async def chat(request: Request, req: ChatRequest):
    genai.configure(api_key=settings.gemini_api_key)

    prompt = f"""You are an expert AI research assistant. The user researched: "{req.topic}".
Live Context: {req.context}

Question: {req.question}

Answer concisely in 2-3 sentences. Use the provided context, but if the context lacks the answer, use your own broad knowledge to provide the most accurate response."""

    last_err = ""
    for model_name in CHAT_MODELS:
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.7, max_output_tokens=400
                ),
            )
            return ChatResponse(answer=response.text.strip())
        except Exception as e:
            logger.warning(f"Chat model {model_name} failed: {e}")
            last_err = str(e)

    raise HTTPException(status_code=500, detail=f"Chat failed: {last_err}")
