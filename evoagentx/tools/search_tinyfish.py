import os
from typing import Dict, Any, Optional, List
from urllib.parse import urlparse

import requests
from pydantic import Field

from .search_base import SearchBase
from .tool import Tool, Toolkit
from evoagentx.core.logging import logger


TINYFISH_SEARCH_URL = "https://api.search.tinyfish.ai/"
TINYFISH_FETCH_URL = "https://api.fetch.tinyfish.ai"
# The Search API returns at most 10 results per page, and Fetch reads at most 10 URLs per call.
TINYFISH_MAX_RESULTS = 10


class SearchTinyFish(SearchBase):
    """
    TinyFish search tool. Searches the web through the TinyFish Search API and can
    read the result pages as markdown through the TinyFish Fetch API in one call.
    """

    api_key: Optional[str] = Field(default=None, description="TinyFish API key")
    content_mode: Optional[str] = Field(default="snippet", description="Content mode: 'snippet' or 'page'")
    timeout: Optional[int] = Field(default=60, description="Request timeout in seconds")

    def __init__(
        self,
        name: str = "SearchTinyFish",
        num_search_pages: Optional[int] = 5,
        max_content_words: Optional[int] = None,
        api_key: Optional[str] = None,
        content_mode: Optional[str] = "snippet",
        timeout: Optional[int] = 60,
        **kwargs
    ):
        """
        Initialize the TinyFish Search tool.

        Args:
            name (str): Name of the tool
            num_search_pages (int): Number of search results to retrieve (1 to 10)
            max_content_words (int): Maximum number of words to include in content
            api_key (str): TinyFish API key (can also use TINYFISH_API_KEY env var)
            content_mode (str): 'snippet' (default) returns the search snippet; 'page' also reads
                each result page through TinyFish Fetch and returns its text as markdown
            timeout (int): Request timeout in seconds
            **kwargs: Additional keyword arguments for parent class initialization
        """
        super().__init__(
            name=name,
            num_search_pages=num_search_pages,
            max_content_words=max_content_words,
            api_key=api_key,
            content_mode=content_mode,
            timeout=timeout,
            **kwargs
        )

        self.api_key = api_key or os.getenv("TINYFISH_API_KEY", "")
        self.content_mode = content_mode
        self.timeout = timeout

        if not self.api_key:
            logger.warning("TinyFish API key not found. Set TINYFISH_API_KEY environment variable or pass api_key parameter.")

    def _headers(self) -> Dict[str, str]:
        return {"X-API-Key": self.api_key, "Accept": "application/json", "X-TF-Client-Name": "evoagentx"}

    @staticmethod
    def _status_error(status_code: int, what: str) -> str:
        if status_code in (401, 403):
            return f"TinyFish {what} failed: invalid or missing API key. Please set TINYFISH_API_KEY environment variable."
        if status_code == 429:
            return f"TinyFish {what} rate limit exceeded. Please try again later."
        return f"TinyFish {what} failed with HTTP status {status_code}."

    @staticmethod
    def _host_matches(url: str, domains: List[str]) -> bool:
        host = (urlparse(url).hostname or "").lower()
        return any(host == d or host.endswith("." + d) for d in domains)

    def _fetch_pages(self, urls: List[str]) -> Dict[str, Dict[str, Any]]:
        """
        Read the given pages through TinyFish Fetch in one request.

        Returns:
            Dict[str, Dict[str, Any]]: Fetch result per requested URL. Pages that could
            not be read are left out, so callers keep the search snippet for them.
        """
        response = requests.post(
            TINYFISH_FETCH_URL,
            headers=self._headers(),
            json={"urls": urls, "format": "markdown"},
            timeout=self.timeout,
        )
        if response.status_code != 200:
            raise RuntimeError(self._status_error(response.status_code, "fetch"))

        pages = {}
        for page in response.json().get("results") or []:
            if page.get("url") and page.get("text"):
                pages[page["url"]] = page
        return pages

    def search(
        self,
        query: str,
        num_search_pages: int = None,
        max_content_words: int = None,
        content_mode: str = None,
        include_domains: List[str] = None,
        exclude_domains: List[str] = None,
        location: str = None,
        language: str = None,
    ) -> Dict[str, Any]:
        """
        Search the web with TinyFish.

        Args:
            query (str): The search query
            num_search_pages (int): Number of search results to retrieve (1 to 10)
            max_content_words (int): Maximum number of words to include in content
            content_mode (str): 'snippet' or 'page' (reads each result page as markdown)
            include_domains (List[str]): Only include results from these domains
            exclude_domains (List[str]): Exclude results from these domains
            location (str): Two-letter country code for localized results (e.g., 'US', 'GB')
            language (str): Language code for results (e.g., 'en', 'de')

        Returns:
            Dict[str, Any]: Contains search results and optional error message
        """
        num_search_pages = num_search_pages or self.num_search_pages or 5
        num_search_pages = max(1, min(int(num_search_pages), TINYFISH_MAX_RESULTS))
        max_content_words = max_content_words or self.max_content_words
        content_mode = content_mode or self.content_mode

        if not self.api_key:
            error_msg = (
                "TinyFish API key is required. Please set TINYFISH_API_KEY environment variable "
                "or pass api_key parameter. Get your key from: https://agent.tinyfish.ai/api-keys"
            )
            logger.error(error_msg)
            return {"results": [], "error": error_msg}

        params = {"query": query}
        if include_domains:
            params["include_domains"] = ",".join(include_domains)
        if exclude_domains:
            params["exclude_domains"] = ",".join(exclude_domains)
        if location:
            params["location"] = location
        if language:
            params["language"] = language

        try:
            logger.info(f"Searching TinyFish: {query}, num_results={num_search_pages}, content_mode={content_mode}")
            response = requests.get(TINYFISH_SEARCH_URL, headers=self._headers(), params=params, timeout=self.timeout)
            if response.status_code != 200:
                error_msg = self._status_error(response.status_code, "search")
                logger.error(error_msg)
                return {"results": [], "error": error_msg}

            items = []
            excluded = [d.lower() for d in exclude_domains or []]
            for item in response.json().get("results") or []:
                url = item.get("url")
                if not url:
                    continue
                # The API may return other pages of an excluded site, so filter again here.
                if excluded and self._host_matches(url, excluded):
                    continue
                items.append(item)
                if len(items) >= num_search_pages:
                    break

            pages = {}
            if content_mode == "page" and items:
                try:
                    pages = self._fetch_pages([item["url"] for item in items])
                except Exception as e:
                    logger.warning(f"TinyFish fetch failed, returning search snippets only: {e}")

            results = []
            for item in items:
                page = pages.get(item["url"])
                content = page["text"] if page else (item.get("snippet") or "")
                if content and max_content_words:
                    content = self._truncate_content(content, max_content_words)
                entry = {
                    "title": item.get("title") or (page or {}).get("title") or "No Title",
                    "content": content,
                    "url": item["url"],
                }
                if item.get("date"):
                    entry["published_date"] = item["date"]
                if item.get("site_name"):
                    entry["site_name"] = item["site_name"]
                results.append(entry)

            logger.info(f"Successfully retrieved {len(results)} results from TinyFish")
            return {"results": results, "error": None}

        except Exception as e:
            error_msg = f"TinyFish search failed: {str(e)}"
            logger.error(error_msg)
            return {"results": [], "error": error_msg}


class TinyFishSearchTool(Tool):
    name: str = "tinyfish_search"
    description: str = (
        "Search the web using TinyFish. Returns ranked results with title, URL and snippet, "
        "and can read each result page as markdown (content_mode='page')."
    )
    inputs: Dict[str, Dict[str, str]] = {
        "query": {
            "type": "string",
            "description": "The search query to execute"
        },
        "num_search_pages": {
            "type": "integer",
            "description": "Number of search results to retrieve, 1 to 10. Default: 5"
        },
        "max_content_words": {
            "type": "integer",
            "description": "Maximum number of words to include in content per result. None means no limit. Default: None"
        },
        "content_mode": {
            "type": "string",
            "description": "Content mode: 'snippet' (default) or 'page' (read each result page as markdown)"
        },
        "include_domains": {
            "type": "string",
            "description": "Comma-separated list of domains to include (e.g., 'arxiv.org,github.com')"
        },
        "exclude_domains": {
            "type": "string",
            "description": "Comma-separated list of domains to exclude"
        },
        "location": {
            "type": "string",
            "description": "Two-letter country code for localized results (e.g., 'US', 'GB')"
        },
        "language": {
            "type": "string",
            "description": "Language code for results (e.g., 'en', 'de')"
        }
    }
    required: Optional[List[str]] = ["query"]

    def __init__(self, search_tinyfish: SearchTinyFish = None):
        super().__init__()
        self.search_tinyfish = search_tinyfish

    def __call__(
        self,
        query: str,
        num_search_pages: int = None,
        max_content_words: int = None,
        content_mode: str = None,
        include_domains: str = None,
        exclude_domains: str = None,
        location: str = None,
        language: str = None,
    ) -> Dict[str, Any]:
        """Execute TinyFish search using the SearchTinyFish instance."""
        if not self.search_tinyfish:
            raise RuntimeError("TinyFish search instance not initialized")

        try:
            include_domain_list = [d.strip() for d in include_domains.split(",") if d.strip()] if include_domains else None
            exclude_domain_list = [d.strip() for d in exclude_domains.split(",") if d.strip()] if exclude_domains else None

            return self.search_tinyfish.search(
                query=query,
                num_search_pages=num_search_pages,
                max_content_words=max_content_words,
                content_mode=content_mode,
                include_domains=include_domain_list,
                exclude_domains=exclude_domain_list,
                location=location,
                language=language,
            )
        except Exception as e:
            return {"results": [], "error": f"Error executing TinyFish search: {str(e)}"}


class TinyFishSearchToolkit(Toolkit):
    def __init__(
        self,
        name: str = "TinyFishSearchToolkit",
        api_key: Optional[str] = None,
        num_search_pages: Optional[int] = 5,
        max_content_words: Optional[int] = None,
        content_mode: Optional[str] = "snippet",
        **kwargs
    ):
        """
        Initialize TinyFish Search Toolkit.

        Args:
            name (str): Name of the toolkit
            api_key (str): TinyFish API key
            num_search_pages (int): Default number of search results to retrieve (1 to 10)
            max_content_words (int): Default maximum words per result content
            content_mode (str): Default content mode - 'snippet' or 'page'
            **kwargs: Additional keyword arguments
        """
        search_tinyfish = SearchTinyFish(
            name="SearchTinyFish",
            api_key=api_key,
            num_search_pages=num_search_pages,
            max_content_words=max_content_words,
            content_mode=content_mode,
            **kwargs
        )

        tools = [
            TinyFishSearchTool(search_tinyfish=search_tinyfish)
        ]

        super().__init__(name=name, tools=tools)

        self.search_tinyfish = search_tinyfish
