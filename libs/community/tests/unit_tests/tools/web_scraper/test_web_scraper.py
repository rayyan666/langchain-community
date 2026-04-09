"""Unit tests for the advanced WebScraperTool."""
import json
from unittest.mock import MagicMock, patch

import pytest

from langchain_community.tools.web_scraper.tool import (
    WebScraperTool,
    _check_robots,
    _extract_with_bs4,
    _extract_with_trafilatura,
    _format_output,
    _validate_url,
)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

SIMPLE_HTML = """
<html>
<head>
    <title>Test Article</title>
    <meta name="author" content="Jane Doe"/>
</head>
<body>
    <nav>Navigation noise</nav>
    <article>
        <h1>Main Heading</h1>
        <p>This is the main article content.</p>
    </article>
    <footer>Footer noise</footer>
    <script>alert('noise')</script>
</body>
</html>
"""


def _mock_httpx_get(html: str = SIMPLE_HTML, status: int = 200) -> MagicMock:
    mock = MagicMock()
    mock.text = html
    mock.status_code = status
    mock.raise_for_status = MagicMock()
    return mock


# ---------------------------------------------------------------------------
# URL validation tests
# ---------------------------------------------------------------------------

def test_validate_url_valid() -> None:
    assert _validate_url("https://example.com") is None


def test_validate_url_http() -> None:
    assert _validate_url("http://example.com") is None


def test_validate_url_invalid_scheme() -> None:
    result = _validate_url("ftp://example.com")
    assert result is not None
    assert "ftp" in result


def test_validate_url_missing_domain() -> None:
    result = _validate_url("https://")
    assert result is not None


# ---------------------------------------------------------------------------
# BeautifulSoup extraction tests
# ---------------------------------------------------------------------------

def test_bs4_extracts_title() -> None:
    result = _extract_with_bs4(SIMPLE_HTML)
    assert result["title"] == "Test Article"


def test_bs4_extracts_author() -> None:
    result = _extract_with_bs4(SIMPLE_HTML)
    assert result["author"] == "Jane Doe"


def test_bs4_removes_scripts() -> None:
    result = _extract_with_bs4(SIMPLE_HTML)
    assert "alert" not in result["content"]


def test_bs4_removes_nav_footer() -> None:
    result = _extract_with_bs4(SIMPLE_HTML)
    assert "Navigation noise" not in result["content"]
    assert "Footer noise" not in result["content"]


def test_bs4_extracts_content() -> None:
    result = _extract_with_bs4(SIMPLE_HTML)
    assert "main article content" in result["content"]


def test_bs4_extraction_method() -> None:
    result = _extract_with_bs4(SIMPLE_HTML)
    assert result["extraction_method"] == "beautifulsoup"


# ---------------------------------------------------------------------------
# Format output tests
# ---------------------------------------------------------------------------

def _base_extracted() -> dict:
    return {
        "content": "Hello world content",
        "title": "Test Title",
        "author": "Author Name",
        "date": "2024-01-01",
        "extraction_method": "beautifulsoup",
    }


def test_format_text_includes_title() -> None:
    result = _format_output(_base_extracted(), "https://x.com", 5000, "text", None, 0.5)
    assert "Test Title" in result


def test_format_text_includes_content() -> None:
    result = _format_output(_base_extracted(), "https://x.com", 5000, "text", None, 0.5)
    assert "Hello world content" in result


def test_format_markdown_has_header() -> None:
    result = _format_output(_base_extracted(), "https://x.com", 5000, "markdown", None, 0.5)
    assert result.startswith("# Test Title")


def test_format_json_is_valid() -> None:
    result = _format_output(_base_extracted(), "https://x.com", 5000, "json", None, 0.5)
    parsed = json.loads(result)
    assert parsed["title"] == "Test Title"
    assert parsed["content"] == "Hello world content"
    assert parsed["truncated"] is False


def test_format_json_truncation_flag() -> None:
    extracted = _base_extracted()
    extracted["content"] = "A" * 200
    result = _format_output(extracted, "https://x.com", 10, "json", None, 0.5)
    parsed = json.loads(result)
    assert parsed["truncated"] is True


def test_format_robots_warning_prepended() -> None:
    result = _format_output(
        _base_extracted(), "https://x.com", 5000, "text",
        "Warning: robots.txt disallows", 0.5
    )
    assert result.startswith("Warning:")


def test_format_empty_content() -> None:
    extracted = _base_extracted()
    extracted["content"] = ""
    result = _format_output(extracted, "https://x.com", 5000, "text", None, 0.5)
    assert "(no content extracted)" in result


# ---------------------------------------------------------------------------
# Tool config tests
# ---------------------------------------------------------------------------

def test_tool_name() -> None:
    assert WebScraperTool().name == "web_scraper"


def test_tool_has_description() -> None:
    assert len(WebScraperTool().description) > 0


def test_tool_default_output_format() -> None:
    assert WebScraperTool().output_format == "text"


def test_tool_default_max_retries() -> None:
    assert WebScraperTool().max_retries == 3


def test_tool_default_respect_robots() -> None:
    assert WebScraperTool().respect_robots_txt is True


# ---------------------------------------------------------------------------
# Integration-style tests (mocked network)
# ---------------------------------------------------------------------------

def test_scrape_returns_content() -> None:
    tool = WebScraperTool(respect_robots_txt=False)
    with patch("httpx.get", return_value=_mock_httpx_get()):
        result = tool._run("https://example.com")
    assert isinstance(result, str)
    assert len(result) > 0


def test_scrape_invalid_url() -> None:
    tool = WebScraperTool()
    result = tool._run("not-a-url")
    assert "Invalid" in result


def test_scrape_network_error_retries() -> None:
    tool = WebScraperTool(max_retries=3, respect_robots_txt=False)
    with patch("httpx.get", side_effect=Exception("connection refused")):
        result = tool._run("https://example.com")
    assert "Failed to fetch" in result
    assert "3 attempts" in result


def test_scrape_json_output() -> None:
    tool = WebScraperTool(output_format="json", respect_robots_txt=False)
    with patch("httpx.get", return_value=_mock_httpx_get()):
        result = tool._run("https://example.com")
    parsed = json.loads(result)
    assert "url" in parsed
    assert "content" in parsed
    assert "title" in parsed


def test_scrape_markdown_output() -> None:
    tool = WebScraperTool(output_format="markdown", respect_robots_txt=False)
    with patch("httpx.get", return_value=_mock_httpx_get()):
        result = tool._run("https://example.com")
    assert "#" in result


def test_scrape_truncation() -> None:
    tool = WebScraperTool(max_chars=50, respect_robots_txt=False)
    long_html = f"<html><body><p>{'word ' * 500}</p></body></html>"
    with patch("httpx.get", return_value=_mock_httpx_get(html=long_html)):
        result = tool._run("https://example.com")
    assert "truncated" in result


# ---------------------------------------------------------------------------
# Async tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_arun_invalid_url() -> None:
    tool = WebScraperTool()
    result = await tool._arun("ftp://bad")
    assert "Invalid" in result


@pytest.mark.asyncio
async def test_arun_returns_string() -> None:
    tool = WebScraperTool(respect_robots_txt=False)
    with patch("httpx.get", return_value=_mock_httpx_get()):
        result = await tool._arun("https://example.com")
    assert isinstance(result, str)