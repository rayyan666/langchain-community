# flake8: noqa
"""Advanced web scraper tool with intelligent content extraction,
metadata parsing, retry logic, and multiple output formats."""

import asyncio
import time
from typing import Any, Dict, List, Literal, Optional
from urllib.parse import urlparse

from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool
from pydantic import ConfigDict, Field


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_url(url: str) -> Optional[str]:
    """Return error string if URL is invalid, else None."""
    try:
        parsed = urlparse(url.strip())
        if parsed.scheme not in ("http", "https"):
            return f"Invalid URL scheme '{parsed.scheme}'. Use http:// or https://"
        if not parsed.netloc:
            return f"Invalid URL — missing domain: '{url}'"
    except Exception as e:
        return f"URL parsing error: {e}"
    return None


def _check_robots(url: str) -> Optional[str]:
    """
    Return a warning string if robots.txt disallows scraping, else None.
    Non-blocking — if robots.txt can't be fetched, scraping proceeds.
    """
    try:
        import urllib.robotparser
        parsed = urlparse(url)
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        rp = urllib.robotparser.RobotFileParser()
        rp.set_url(robots_url)
        rp.read()
        if not rp.can_fetch("*", url):
            return (
                f"Warning: robots.txt at {parsed.netloc} disallows scraping this URL. "
                "Proceeding anyway — verify you have permission to scrape this site."
            )
    except Exception:
        pass
    return None


def _fetch_html(url: str, timeout: int, headers: Dict[str, str]) -> tuple[str, str]:
    """
    Fetch raw HTML. Returns (html, error).
    error is empty string on success.
    """
    try:
        import httpx
        response = httpx.get(
            url,
            headers=headers,
            timeout=timeout,
            follow_redirects=True,
        )
        response.raise_for_status()
        return response.text, ""
    except ImportError:
        return "", "httpx is not installed. Run: pip install httpx"
    except Exception as e:
        return "", str(e)


def _extract_with_trafilatura(html: str, url: str) -> Dict[str, Any]:
    """
    Extract content using trafilatura — best for articles and blog posts.
    Returns dict with content, title, author, date.
    """
    try:
        import trafilatura

        result = trafilatura.extract(
            html,
            url=url,
            include_comments=False,
            include_tables=True,
            with_metadata=True,
            output_format="python",
        )

        if result and isinstance(result, dict):
            return {
                "content": result.get("text", ""),
                "title": result.get("title", ""),
                "author": result.get("author", ""),
                "date": result.get("date", ""),
                "extraction_method": "trafilatura",
            }

        # Fallback: try without metadata
        text = trafilatura.extract(html, include_comments=False)
        if text:
            return {
                "content": text,
                "title": "",
                "author": "",
                "date": "",
                "extraction_method": "trafilatura",
            }
    except ImportError:
        pass
    except Exception:
        pass

    return {}


def _extract_with_bs4(html: str) -> Dict[str, Any]:
    """
    Fallback extraction using BeautifulSoup.
    Strips scripts/styles and returns clean text.
    """
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")

        title = ""
        title_tag = soup.find("title")
        if title_tag:
            title = title_tag.get_text(strip=True)

        # Try og:title if title tag is generic
        og_title = soup.find("meta", property="og:title")
        if og_title and og_title.get("content"):
            title = og_title["content"]

        # Try meta author
        author = ""
        author_tag = soup.find("meta", attrs={"name": "author"})
        if author_tag and author_tag.get("content"):
            author = author_tag["content"]

        # Try meta date
        date = ""
        for attr in ["article:published_time", "datePublished", "date"]:
            date_tag = soup.find("meta", attrs={"property": attr}) or \
                       soup.find("meta", attrs={"name": attr})
            if date_tag and date_tag.get("content"):
                date = date_tag["content"]
                break

        # Strip noise tags
        for tag in soup(["script", "style", "nav", "footer",
                         "header", "aside", "advertisement"]):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)
        lines = [l for l in text.splitlines() if l.strip()]
        content = "\n".join(lines)

        return {
            "content": content,
            "title": title,
            "author": author,
            "date": date,
            "extraction_method": "beautifulsoup",
        }

    except ImportError:
        return {
            "content": "",
            "title": "",
            "author": "",
            "date": "",
            "extraction_method": "none",
        }


def _format_output(
    extracted: Dict[str, Any],
    url: str,
    max_chars: int,
    output_format: str,
    robots_warning: Optional[str],
    fetch_time: float,
) -> str:
    """Format the extraction result based on output_format."""
    content = extracted.get("content", "")
    title = extracted.get("title", "")
    author = extracted.get("author", "")
    date = extracted.get("date", "")
    method = extracted.get("extraction_method", "unknown")

    truncated = False
    if len(content) > max_chars:
        content = content[:max_chars] + f"\n... [truncated: content exceeded {max_chars} chars]"
        truncated = True

    if not content.strip():
        content = "(no content extracted)"

    prefix = ""
    if robots_warning:
        prefix = robots_warning + "\n\n"

    if output_format == "json":
        import json
        result = {
            "url": url,
            "title": title,
            "author": author,
            "date": date,
            "content": content,
            "truncated": truncated,
            "extraction_method": method,
            "fetch_time_seconds": round(fetch_time, 2),
        }
        return prefix + json.dumps(result, indent=2, ensure_ascii=False)

    elif output_format == "markdown":
        parts = []
        if title:
            parts.append(f"# {title}")
        if author or date:
            meta = " | ".join(filter(None, [author, date]))
            parts.append(f"*{meta}*")
        if title or author or date:
            parts.append("")
        parts.append(content)
        parts.append(f"\n---\n*Source: {url} | Extracted via {method} in {fetch_time:.2f}s*")
        return prefix + "\n".join(parts)

    else:  # text (default)
        parts = []
        if title:
            parts.append(f"Title: {title}")
        if author:
            parts.append(f"Author: {author}")
        if date:
            parts.append(f"Date: {date}")
        if parts:
            parts.append("")
        parts.append(content)
        parts.append(f"\n[Source: {url} | Method: {method} | Time: {fetch_time:.2f}s]")
        return prefix + "\n".join(parts)


# ---------------------------------------------------------------------------
# Main tool
# ---------------------------------------------------------------------------

class WebScraperTool(BaseTool):
    """
    Advanced web scraper with:
    - Dual extraction: trafilatura (smart) + BeautifulSoup (fallback)
    - Metadata extraction: title, author, date
    - Retry with exponential backoff
    - robots.txt awareness
    - Multiple output formats: text, markdown, json
    - Output truncation with configurable limit
    """

    name: str = "web_scraper"
    description: str = (
        "Scrapes and extracts the main content from a web page URL. "
        "Intelligently extracts article text, title, author, and date "
        "while filtering out navigation, ads, and boilerplate. "
        "Input should be a full URL including http:// or https://. "
        "Supports output_format: 'text' (default), 'markdown', or 'json'."
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)

    max_chars: int = 5000
    timeout: int = 10
    max_retries: int = 3
    output_format: Literal["text", "markdown", "json"] = "text"
    respect_robots_txt: bool = True
    user_agent: str = (
        "Mozilla/5.0 (compatible; LangChainBot/1.0; +https://langchain.com)"
    )

    def _scrape(self, url: str) -> str:
        """Core scraping logic with retry and dual extraction."""
        url = url.strip()

        # Layer 1 — URL validation
        url_error = _validate_url(url)
        if url_error:
            return url_error

        # Layer 2 — robots.txt check
        robots_warning = None
        if self.respect_robots_txt:
            robots_warning = _check_robots(url)

        # Layer 3 — fetch with retry + exponential backoff
        headers = {"User-Agent": self.user_agent}
        html = ""
        last_error = ""
        fetch_start = time.time()

        for attempt in range(self.max_retries):
            html, error = _fetch_html(url, self.timeout, headers)
            if html:
                break
            last_error = error
            if attempt < self.max_retries - 1:
                wait = 2 ** attempt  # 1s, 2s, 4s
                time.sleep(wait)

        fetch_time = time.time() - fetch_start

        if not html:
            return f"Failed to fetch '{url}' after {self.max_retries} attempts. Last error: {last_error}"

        # Layer 4 — smart extraction (trafilatura first, bs4 fallback)
        extracted = _extract_with_trafilatura(html, url)
        if not extracted.get("content", "").strip():
            extracted = _extract_with_bs4(html)

        # Layer 5 — format and return
        return _format_output(
            extracted=extracted,
            url=url,
            max_chars=self.max_chars,
            output_format=self.output_format,
            robots_warning=robots_warning,
            fetch_time=fetch_time,
        )

    def _run(
        self,
        url: str,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        """Scrape a URL and return extracted content."""
        return self._scrape(url)

    async def _arun(
        self,
        url: str,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> str:
        """Scrape a URL asynchronously."""
        return await asyncio.to_thread(self._scrape, url)