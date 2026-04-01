import asyncio
import logging

from fastapi import APIRouter, HTTPException, Depends, Request
from slowapi import Limiter
from slowapi.util import get_remote_address
from fastapi.concurrency import run_in_threadpool

from config import get_settings, Settings
from schemas import ResearchRequest, ResearchResponse
from services.scraper import search_topic, scrape_url
from services.gemini import run_gemini

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["research"])
limiter = Limiter(key_func=get_remote_address)


@router.post("/research", response_model=ResearchResponse)
@limiter.limit("10/minute")
async def do_research(
    request: Request,
    req: ResearchRequest,
    settings: Settings = Depends(get_settings),
):
    logger.info(f"Research request: topic='{req.topic}' format='{req.format}'")

    # 1. Search for URLs
    if req.mode == "chat":
        urls = []
        logger.info("Fast chat mode selected. Skipping web scrape.")
    else:
        try:
            urls = await asyncio.wait_for(run_in_threadpool(search_topic, req.topic), timeout=15.0)
        except asyncio.TimeoutError:
            urls = []
            logger.warning("search_topic timed out after 15 seconds")

        if not urls:
            logger.warning("Could not retrieve search results. Falling back to LLM base knowledge.")
        else:
            logger.info(f"Found {len(urls)} URLs to scrape")

    # 2. Scrape all URLs concurrently (non-blocking)
    context = "No live web context available. Answer directly using your broad general intelligence." if req.mode == "chat" or not urls else ""
    domain_names = []
    
    if urls:
        scrape_results = await asyncio.gather(*[scrape_url(url) for url in urls])
        for text, domain in scrape_results:
            context += text
            if domain:
                domain_names.append(domain)

    # 3. Run Gemini analysis
    try:
        result = await run_gemini(req.topic, context, domain_names, req.format)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))

    return result
