# flake8: noqa
"""Tool for scraping text content from web pages."""
import asyncio
from typing import Optional

from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool


class WebScraperTool(BaseTool):
    """Tool for scraping visible text content from a web page."""

    name: str = "web_scraper"
    description: str = (
        "Scrapes and returns the visible text content from a given URL. "
        "Useful for reading articles, documentation, or any public webpage. "
        "Input should be a full URL including http:// or https://. "
        "Returns cleaned plain text with scripts and styles removed."
    )
    max_chars: int = 4000

    def _run(
        self,
        url: str,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        """Scrape text content from a URL."""
        try:
            import httpx
            from bs4 import BeautifulSoup
        except ImportError as e:
            return (
                f"Required package not installed: {e}. "
                "Please run: pip install httpx beautifulsoup4"
            )

        try:
            headers = {"User-Agent": "Mozilla/5.0"}
            response = httpx.get(
                url.strip(),
                headers=headers,
                timeout=10,
                follow_redirects=True,
            )
            response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")

            for tag in soup(["script", "style", "nav", "footer", "head"]):
                tag.decompose()

            text = soup.get_text(separator="\n", strip=True)
            lines = [line for line in text.splitlines() if line.strip()]
            cleaned = "\n".join(lines)

            return cleaned[: self.max_chars]

        except Exception as e:
            return f"Failed to scrape '{url}': {e}"

    async def _arun(
        self,
        url: str,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> str:
        """Scrape text content from a URL asynchronously."""
        return await asyncio.to_thread(self._run, url)