from unittest.mock import MagicMock, patch

import pytest

from evoagentx.tools.search_tinyfish import TinyFishSearchToolkit


def _response(status_code=200, payload=None):
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = payload or {}
    return response


SEARCH_PAYLOAD = {
    "query": "agent frameworks",
    "results": [
        {"position": 1, "site_name": "GitHub", "title": "EvoAgentX", "url": "https://github.com/EvoAgentX/EvoAgentX", "snippet": "Self-evolving agents", "date": "2026-10-31"},
        {"position": 2, "site_name": "PyPI", "title": "evoagentx", "url": "https://pypi.org/project/evoagentx/", "snippet": "Install with pip"},
        {"position": 3, "site_name": "Docs", "title": "No URL", "url": "", "snippet": "dropped"},
        {"position": 4, "site_name": "arXiv", "title": "Paper", "url": "https://arxiv.org/abs/2507.03616", "snippet": "The paper"},
    ],
    "total_results": 4,
    "page": 0,
}


@pytest.fixture
def search_tool():
    return TinyFishSearchToolkit(api_key="tf-test-key").get_tool("tinyfish_search")


def test_search_tinyfish_tool_returns_snippets_and_sends_filters(search_tool):
    with patch("evoagentx.tools.search_tinyfish.requests.get", return_value=_response(payload=SEARCH_PAYLOAD)) as get:
        result = search_tool(
            query="agent frameworks",
            num_search_pages=2,
            include_domains="github.com, pypi.org",
            location="US",
            language="en",
        )

    assert result["error"] is None
    assert result["results"] == [
        {"title": "EvoAgentX", "content": "Self-evolving agents", "url": "https://github.com/EvoAgentX/EvoAgentX", "published_date": "2026-10-31", "site_name": "GitHub"},
        {"title": "evoagentx", "content": "Install with pip", "url": "https://pypi.org/project/evoagentx/", "site_name": "PyPI"},
    ]
    args, kwargs = get.call_args
    assert args[0] == "https://api.search.tinyfish.ai/"
    assert kwargs["headers"]["X-API-Key"] == "tf-test-key"
    assert kwargs["headers"]["X-TF-Client-Name"] == "evoagentx"
    assert kwargs["params"] == {"query": "agent frameworks", "include_domains": "github.com,pypi.org", "location": "US", "language": "en"}


def test_search_tinyfish_tool_drops_excluded_hosts_the_api_returns(search_tool):
    with patch("evoagentx.tools.search_tinyfish.requests.get", return_value=_response(payload=SEARCH_PAYLOAD)) as get:
        result = search_tool(query="agent frameworks", exclude_domains="github.com")

    assert [r["url"] for r in result["results"]] == ["https://pypi.org/project/evoagentx/", "https://arxiv.org/abs/2507.03616"]
    assert get.call_args.kwargs["params"]["exclude_domains"] == "github.com"


def test_search_tinyfish_tool_reads_pages_in_one_fetch_and_keeps_snippets_for_failures(search_tool):
    fetch_payload = {
        "results": [
            {"url": "https://github.com/EvoAgentX/EvoAgentX", "title": "EvoAgentX", "text": "one two three four five six"},
        ],
        "errors": [{"url": "https://pypi.org/project/evoagentx/", "error": "page_not_found", "status": 404}],
    }
    with patch("evoagentx.tools.search_tinyfish.requests.get", return_value=_response(payload=SEARCH_PAYLOAD)), \
         patch("evoagentx.tools.search_tinyfish.requests.post", return_value=_response(payload=fetch_payload)) as post:
        result = search_tool(query="agent frameworks", num_search_pages=2, content_mode="page", max_content_words=3)

    assert [r["content"] for r in result["results"]] == ["one two three ...", "Install with pip"]
    post.assert_called_once()
    args, kwargs = post.call_args
    assert args[0] == "https://api.fetch.tinyfish.ai"
    assert kwargs["headers"]["X-API-Key"] == "tf-test-key"
    assert kwargs["json"] == {"urls": ["https://github.com/EvoAgentX/EvoAgentX", "https://pypi.org/project/evoagentx/"], "format": "markdown"}


def test_search_tinyfish_tool_returns_snippets_when_fetch_fails(search_tool):
    with patch("evoagentx.tools.search_tinyfish.requests.get", return_value=_response(payload=SEARCH_PAYLOAD)), \
         patch("evoagentx.tools.search_tinyfish.requests.post", return_value=_response(status_code=500)):
        result = search_tool(query="agent frameworks", num_search_pages=1, content_mode="page")

    assert result["error"] is None
    assert result["results"][0]["content"] == "Self-evolving agents"


def test_search_tinyfish_tool_caps_results_at_ten(search_tool):
    payload = {"results": [{"title": f"r{i}", "url": f"https://example.com/{i}", "snippet": "s"} for i in range(15)]}
    with patch("evoagentx.tools.search_tinyfish.requests.get", return_value=_response(payload=payload)):
        result = search_tool(query="many", num_search_pages=50)

    assert len(result["results"]) == 10


@pytest.mark.parametrize(
    "status_code, message",
    [
        (401, "invalid or missing API key"),
        (403, "invalid or missing API key"),
        (429, "rate limit exceeded"),
        (500, "HTTP status 500"),
    ],
)
def test_search_tinyfish_tool_reports_api_errors(search_tool, status_code, message):
    with patch("evoagentx.tools.search_tinyfish.requests.get", return_value=_response(status_code=status_code)):
        result = search_tool(query="agent frameworks")

    assert result["results"] == []
    assert message in result["error"]
    assert "tf-test-key" not in result["error"]


def test_search_tinyfish_tool_asks_for_a_key_without_calling_the_api(monkeypatch):
    monkeypatch.delenv("TINYFISH_API_KEY", raising=False)
    tool = TinyFishSearchToolkit().get_tool("tinyfish_search")
    with patch("evoagentx.tools.search_tinyfish.requests.get") as get:
        result = tool(query="agent frameworks")

    get.assert_not_called()
    assert "TINYFISH_API_KEY" in result["error"]
