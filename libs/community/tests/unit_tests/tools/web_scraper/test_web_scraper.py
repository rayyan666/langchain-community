"""Unit tests for WebScraperTool."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from langchain_community.tools.web_scraper.tool import WebScraperTool


def _make_mock_response(html: str) -> MagicMock:
    mock = MagicMock()
    mock.text = html
    mock.raise_for_status = MagicMock()
    return mock


def test_scraper_returns_text() -> None:
    tool = WebScraperTool()
    html = "<html><body><p>Hello world</p></body></html>"
    with patch("httpx.get", return_value=_make_mock_response(html)):
        result = tool._run("https://example.com")
    assert "Hello world" in result


def test_scraper_removes_scripts() -> None:
    tool = WebScraperTool()
    html = "<html><body><script>alert('x')</script><p>Clean text</p></body></html>"
    with patch("httpx.get", return_value=_make_mock_response(html)):
        result = tool._run("https://example.com")
    assert "alert" not in result
    assert "Clean text" in result


def test_scraper_respects_max_chars() -> None:
    tool = WebScraperTool(max_chars=10)
    html = "<html><body><p>" + "A" * 500 + "</p></body></html>"
    with patch("httpx.get", return_value=_make_mock_response(html)):
        result = tool._run("https://example.com")
    assert len(result) <= 10


def test_scraper_handles_http_error() -> None:
    tool = WebScraperTool()
    with patch("httpx.get", side_effect=Exception("Connection refused")):
        result = tool._run("https://bad-url.com")
    assert "Failed to scrape" in result


def test_scraper_tool_name() -> None:
    tool = WebScraperTool()
    assert tool.name == "web_scraper"


def test_scraper_tool_has_description() -> None:
    tool = WebScraperTool()
    assert len(tool.description) > 0


@pytest.mark.asyncio
async def test_scraper_arun() -> None:
    tool = WebScraperTool()
    html = "<html><body><p>Async content</p></body></html>"
    with patch("httpx.get", return_value=_make_mock_response(html)):
        result = await tool._arun("https://example.com")
    assert "Async content" in result