import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


# --- Health check ---

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


# --- Input validation ---

def test_research_missing_topic():
    response = client.post("/api/research", json={"format": "summary"})
    assert response.status_code == 422


def test_research_topic_too_short():
    response = client.post("/api/research", json={"topic": "ab", "format": "summary"})
    assert response.status_code == 422


def test_research_invalid_format():
    response = client.post("/api/research", json={"topic": "quantum computing", "format": "invalid"})
    assert response.status_code == 422


def test_research_topic_too_long():
    long_topic = "a" * 301
    response = client.post("/api/research", json={"topic": long_topic, "format": "summary"})
    assert response.status_code == 422


# --- Successful research flow (mocked) ---

MOCK_GEMINI_RESPONSE = {
    "summary": "Test summary",
    "keyPoints": ["point 1", "point 2"],
    "pros": ["pro 1"],
    "cons": ["con 1"],
    "followUpQuestions": ["question?"],
    "sources": [{"name": "example.com", "confidence": 90, "note": "test"}],
    "accuracyScore": 85,
    "conflictNote": "",
    "voiceSummary": "Voice version here",
}


@pytest.mark.asyncio
@patch("routers.research.search_topic", return_value=["https://example.com"])
@patch("routers.research.scrape_url", new_callable=AsyncMock, return_value=("scraped content", "example.com"))
@patch("routers.research.run_gemini", new_callable=AsyncMock, return_value=MOCK_GEMINI_RESPONSE)
async def test_research_success(mock_gemini, mock_scrape, mock_search):
    response = client.post("/api/research", json={"topic": "quantum computing", "format": "summary"})
    assert response.status_code == 200
    data = response.json()
    assert "summary" in data
    assert "keyPoints" in data
    assert isinstance(data["sources"], list)


# --- No search results ---

@pytest.mark.asyncio
@patch("routers.research.search_topic", return_value=[])
async def test_research_no_urls(mock_search):
    response = client.post("/api/research", json={"topic": "quantum computing", "format": "summary"})
    assert response.status_code == 502


# --- Gemini failure ---

@pytest.mark.asyncio
@patch("routers.research.search_topic", return_value=["https://example.com"])
@patch("routers.research.scrape_url", new_callable=AsyncMock, return_value=("content", "example.com"))
@patch("routers.research.run_gemini", new_callable=AsyncMock, side_effect=RuntimeError("All models failed"))
async def test_research_gemini_failure(mock_gemini, mock_scrape, mock_search):
    response = client.post("/api/research", json={"topic": "quantum computing", "format": "summary"})
    assert response.status_code == 500
