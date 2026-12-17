from email.mime import text

from langchain.tools import tool
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse
from tavily import TavilyClient
import os
from dotenv import load_dotenv
from rich import print

load_dotenv()

# Initialize Tavily
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


# Web Search Tool
@tool
def web_search(query: str) -> str:
    """
    Search the web for recent and reliable information.
    Returns titles, URLs, and snippets.
    """

    try:
        result = tavily.search(
            query=query,
            max_results=5
        )

        out = []

        for r in result.get("results", []):
            out.append(
                f"Title: {r.get('title', 'No title')}\n"
                f"URL: {r.get('url', 'No URL')}\n"
                f"Snippet: {r.get('content', '')[:300]}\n"
            )

        if not out:
            return "ERROR: No search results found."

        return "\n----\n".join(out)

    except Exception as e:
        return f"ERROR: Web search failed.\nDETAILS: {str(e)}"


# Web Scraping Tool
@tool
def scrape_url(url: str) -> str:
    """
    Scrape a webpage and return its URL, status, and clean text.
    Detects CAPTCHA pages and insufficient webpage content.
    """

    try:
        parsed = urlparse(url)

        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return "ERROR: Invalid URL."

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-US,en;q=0.9"
        }

        resp = requests.get(
            url,
            headers=headers,
            timeout=15
        )

        resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")

        # Remove unnecessary HTML elements
        for tag in soup([
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "noscript"
        ]):
            tag.decompose()

        text = soup.get_text(separator=" ", strip=True)

        # Detect CAPTCHA or access-blocked pages
        blocked_terms = [
            "checking your browser",
            "recaptcha",
            "verify you are human",
            "access denied",
            "security check",
            "enable javascript and cookies"
        ]

        if any(term in text.lower() for term in blocked_terms):
            return (
                f"ERROR: Website blocked scraping or showed CAPTCHA.\n"
                f"URL: {url}"
            )

        # Check whether useful content was extracted
        if len(text) < 300:
            return (
                f"ERROR: Insufficient webpage content.\n"
                f"URL: {url}"
            )

        # Limit extracted content
        text = text[:3000]

        return (
            f"URL: {resp.url}\n"
            f"STATUS: Successfully scraped\n"
            f"CONTENT:\n{text}"
        )

    except requests.exceptions.Timeout:
        return f"ERROR: Request timed out.\nURL: {url}"

    except requests.exceptions.RequestException as e:
        return (
            f"ERROR: Could not connect to webpage.\n"
            f"URL: {url}\n"
            f"DETAILS: {str(e)}"
        )

    except Exception as e:
        return (
            f"ERROR: Could not scrape URL: {url}\n"
            f"DETAILS: {str(e)}"
        )

