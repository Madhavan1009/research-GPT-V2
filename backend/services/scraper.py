import urllib.parse
import json
import time
import logging
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS

from config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/91.0.4472.124 Safari/537.36"
    )
}


def search_topic(topic: str, max_results: int | None = None) -> list[str]:
    """Search DuckDuckGo with Wikipedia fallback. Returns list of URLs."""
    max_results = max_results or settings.max_search_results
    retries = 5

    # duckduckgo may hang on very long prompts, so truncate to first 100 chars for the query
    search_query = topic[:100] if len(topic) > 100 else topic

    for attempt in range(retries):
        try:
            results = DDGS(timeout=10).text(search_query, max_results=max_results)
            urls = [r["href"] for r in results]
            if urls:
                return urls
            else:
                logger.warning(f"DuckDuckGo attempt {attempt + 1} returned empty list")
                if attempt < retries - 1:
                    time.sleep(1)
        except Exception as e:
            logger.warning(f"DuckDuckGo attempt {attempt + 1} failed: {e}")
            if attempt < retries - 1:
                time.sleep(1)

    logger.info("Falling back to Wikipedia search...")
    try:
        safe_topic = urllib.parse.quote(search_query)
        url = (
            f"https://en.wikipedia.org/w/api.php"
            f"?action=opensearch&search={safe_topic}"
            f"&limit={max_results}&namespace=0&format=json"
        )
        with httpx.Client(headers={"User-Agent": "ResearchGPTBot/1.0"}, timeout=10) as client:
            response = client.get(url)
            response.raise_for_status()
            data = response.json()
            urls = data[3] if len(data) > 3 else []
            if urls:
                return urls
    except Exception as e:
        logger.error(f"Wikipedia fallback failed: {e}")

    return []


async def scrape_url(url: str) -> tuple[str, str | None]:
    """
    Async scrape a URL and return (text_content, domain).
    Uses httpx for non-blocking I/O.
    """
    domain = None
    try:
        parsed = urlparse(url)
        domain = parsed.netloc.replace("www.", "")
    except Exception:
        pass

    try:
        async with httpx.AsyncClient(headers=HEADERS, timeout=settings.scrape_timeout, follow_redirects=True) as client:
            response = await client.get(url)
            response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        for element in soup(["script", "style", "nav", "footer", "header", "form"]):
            element.decompose()

        elements = soup.find_all(["h1", "h2", "h3", "p", "li"])
        text = " ".join(
            el.get_text().strip()
            for el in elements
            if len(el.get_text().strip()) > 20
        )

        content = f"--- SOURCE: {url} ---\n{text[:settings.scrape_char_limit]}\n\n"
        return content, domain

    except Exception as e:
        logger.warning(f"Failed to scrape {url}: {e}")
        return f"--- SOURCE INFO: {url} ---\nCould not scrape: {str(e)}\n\n", domain
