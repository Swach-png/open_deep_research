"""Utility functions and helpers for the Deep Research agent."""

import asyncio
import logging
import os
import sys
import warnings
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Dict, List, Literal, Optional

# Fix UTF-8 encoding for Windows console to prevent UnicodeEncodeError
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import aiohttp
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    MessageLikeRepresentation,
    filter_messages,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import (
    BaseTool,
    InjectedToolArg,
    StructuredTool,
    ToolException,
    tool,
)
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.config import get_store
from mcp import McpError
from tavily import AsyncTavilyClient

from open_deep_research.configuration import Configuration, SearchAPI
from open_deep_research.prompts import summarize_webpage_prompt
from open_deep_research.state import ResearchComplete, Summary

##########################
# Tavily Search Tool Utils
##########################
TAVILY_SEARCH_DESCRIPTION = (
    "A search engine optimized for comprehensive, accurate, and trusted results. "
    "Useful for when you need to answer questions about current events."
)
@tool(description=TAVILY_SEARCH_DESCRIPTION)
async def tavily_search(
    queries: List[str],
    max_results: Annotated[int, InjectedToolArg] = 5,
    topic: Annotated[Literal["general", "news", "finance"], InjectedToolArg] = "general",
    config: RunnableConfig = None
) -> str:
    """Fetch and summarize search results from Tavily search API.

    Args:
        queries: List of search queries to execute
        max_results: Maximum number of results to return per query
        topic: Topic filter for search results (general, news, or finance)
        config: Runtime configuration for API keys and model settings

    Returns:
        Formatted string containing summarized search results
    """
    # Step 1: Execute search queries asynchronously
    search_results = await tavily_search_async(
        queries,
        max_results=max_results,
        topic=topic,
        include_raw_content=True,
        config=config
    )
    
    # Step 2: Deduplicate results by URL to avoid processing the same content multiple times
    unique_results = {}
    for response in search_results:
        for result in response['results']:
            url = result['url']
            if url not in unique_results:
                unique_results[url] = {**result, "query": response['query']}
    
    # Step 3: Set up the summarization model with configuration
    configurable = Configuration.from_runnable_config(config)
    
    # Character limit to stay within model token limits (configurable)
    max_char_to_include = configurable.max_content_length
    
    # Initialize summarization model with retry logic
    model_api_key = get_api_key_for_model(configurable.summarization_model, config)
    
    # Create model based on provider
    if configurable.summarization_model.startswith("openai:"):
        from langchain_openai import ChatOpenAI
        model_name = configurable.summarization_model.split(":", 1)[1]
        summarization_model = ChatOpenAI(
            model=model_name,
            max_tokens=configurable.summarization_model_max_tokens,
            openai_api_key=model_api_key
        )
    elif configurable.summarization_model.startswith("anthropic:"):
        from langchain_anthropic import ChatAnthropic
        model_name = configurable.summarization_model.split(":", 1)[1]
        summarization_model = ChatAnthropic(
            model=model_name,
            max_tokens=configurable.summarization_model_max_tokens,
            anthropic_api_key=model_api_key
        )
    elif configurable.summarization_model.startswith("google_genai:") or configurable.summarization_model.startswith("gemini:"):
        from langchain_google_genai import ChatGoogleGenerativeAI
        model_name = configurable.summarization_model.split(":", 1)[1] if ":" in configurable.summarization_model else configurable.summarization_model
        summarization_model = ChatGoogleGenerativeAI(
            model=model_name,
            max_output_tokens=configurable.summarization_model_max_tokens,
            google_api_key=model_api_key
        )
    else:
        # Fallback to OpenAI
        from langchain_openai import ChatOpenAI
        summarization_model = ChatOpenAI(
            model=configurable.summarization_model,
            max_tokens=configurable.summarization_model_max_tokens,
            openai_api_key=model_api_key
        )
    
    summarization_model = summarization_model.with_structured_output(Summary).with_retry(
        stop_after_attempt=configurable.max_structured_output_retries
    )
    
    # Step 4: Create summarization tasks (skip empty content)
    async def noop():
        """No-op function for results without raw content."""
        return None
    
    summarization_tasks = [
        noop() if not result.get("raw_content") 
        else summarize_webpage(
            summarization_model, 
            result['raw_content'][:max_char_to_include]
        )
        for result in unique_results.values()
    ]
    
    # Step 5: Execute all summarization tasks in parallel
    summaries = await asyncio.gather(*summarization_tasks)
    
    # Step 6: Combine results with their summaries
    summarized_results = {
        url: {
            'title': result['title'], 
            'content': result['content'] if summary is None else summary
        }
        for url, result, summary in zip(
            unique_results.keys(), 
            unique_results.values(), 
            summaries
        )
    }
    
    # Step 7: Format the final output
    if not summarized_results:
        return "No valid search results found. Please try different search queries or use a different search API."
    
    formatted_output = "Search results: \n\n"
    for i, (url, result) in enumerate(summarized_results.items()):
        formatted_output += f"\n\n--- SOURCE {i+1}: {result['title']} ---\n"
        formatted_output += f"URL: {url}\n\n"
        formatted_output += f"SUMMARY:\n{result['content']}\n\n"
        formatted_output += "\n\n" + "-" * 80 + "\n"
    
    return formatted_output

async def tavily_search_async(
    search_queries, 
    max_results: int = 5, 
    topic: Literal["general", "news", "finance"] = "general", 
    include_raw_content: bool = True, 
    config: RunnableConfig = None
):
    """Execute multiple Tavily search queries asynchronously.
    
    Args:
        search_queries: List of search query strings to execute
        max_results: Maximum number of results per query
        topic: Topic category for filtering results
        include_raw_content: Whether to include full webpage content
        config: Runtime configuration for API key access
        
    Returns:
        List of search result dictionaries from Tavily API
    """
    # Initialize the Tavily client with API key from config
    tavily_client = AsyncTavilyClient(api_key=get_tavily_api_key(config))
    
    # Create search tasks for parallel execution
    search_tasks = [
        tavily_client.search(
            query,
            max_results=max_results,
            include_raw_content=include_raw_content,
            topic=topic
        )
        for query in search_queries
    ]
    
    # Execute all search queries in parallel and return results
    search_results = await asyncio.gather(*search_tasks)
    return search_results

##########################
# Reddit Search Tool Utils
##########################

async def _reddit_get_access_token() -> Optional[str]:
    """Get a Reddit access token using refresh token if available, else None.

    Expects environment variables:
    - REDDIT_CLIENT_ID
    - REDDIT_CLIENT_SECRET
    - REDDIT_USER_AGENT (optional, default provided)
    - REDDIT_REFRESH_TOKEN (optional; if present, will be used)
    """
    import aiohttp

    client_id = os.getenv("REDDIT_CLIENT_ID")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET")
    user_agent = os.getenv("REDDIT_USER_AGENT", "ValyouuSocialTrends/0.1 (contact: swachhith.b@valyouu.com)")
    refresh_token = os.getenv("REDDIT_REFRESH_TOKEN")

    if not client_id or not client_secret or not refresh_token:
        return None

    token_url = "https://www.reddit.com/api/v1/access_token"
    auth = aiohttp.BasicAuth(client_id, client_secret)
    data = {"grant_type": "refresh_token", "refresh_token": refresh_token}
    headers = {"User-Agent": user_agent}

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(token_url, data=data, headers=headers, auth=auth) as resp:
                if resp.status != 200:
                    return None
                payload = await resp.json()
                return payload.get("access_token")
    except Exception:
        return None


@tool(description="Reddit search for trends and insights across subreddits and posts")
async def reddit_search(
    queries: List[str],
    subreddits: Optional[List[str]] = None,
    limit_per_query: Annotated[int, InjectedToolArg] = 10,
    sort: Annotated[Literal["relevance", "hot", "top", "new", "comments"], InjectedToolArg] = "relevance",
    time_filter: Annotated[Literal["hour", "day", "week", "month", "year", "all"], InjectedToolArg] = "all",
) -> str:
    """Search Reddit posts and aggregate basic insights.

    Args:
        queries: List of keywords/phrases to search
        subreddits: Optional list of subreddits to restrict search
        limit_per_query: Max results per query
        sort: Reddit sort parameter
        time_filter: Reddit time filter

    Returns:
        A plain text report of matched posts with basic metrics and links
    """
    import aiohttp

    access_token = await _reddit_get_access_token()
    if not access_token:
        return (
            "Reddit access not configured. Set REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET, and "
            "REDDIT_REFRESH_TOKEN in environment to enable Reddit search."
        )

    user_agent = os.getenv("REDDIT_USER_AGENT", "ValyouuSocialTrends/0.1 (contact: swachhith.b@valyouu.com)")
    headers = {"Authorization": f"bearer {access_token}", "User-Agent": user_agent}

    async def _search_single(query: str):
        base_url = "https://oauth.reddit.com/search"
        q = query if not subreddits else f"{query} subreddit:{' OR subreddit:'.join(subreddits)}"
        params = {
            "q": q,
            "limit": str(limit_per_query),
            "sort": sort,
            "t": time_filter,
            "type": "link",
            "restrict_sr": "false",
            "include_over_18": "on",
        }
        async with aiohttp.ClientSession() as session:
            async with session.get(base_url, headers=headers, params=params) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    return [], f"Search error {resp.status}: {text}"
                data = await resp.json()
                children = data.get("data", {}).get("children", [])
                results = []
                for child in children:
                    d = child.get("data", {})
                    results.append({
                        "title": d.get("title"),
                        "subreddit": d.get("subreddit"),
                        "score": d.get("score"),
                        "num_comments": d.get("num_comments"),
                        "permalink": f"https://reddit.com{d.get('permalink', '')}",
                        "url": d.get("url_overridden_by_dest") or d.get("url"),
                        "created_utc": d.get("created_utc"),
                        "author": d.get("author"),
                    })
                return results, None

    # Execute searches sequentially to respect rate limits
    all_results = []
    errors = []
    for q in queries:
        res, err = await _search_single(q)
        if err:
            errors.append(f"{q}: {err}")
        all_results.extend([{**r, "query": q} for r in res])

    if not all_results and errors:
        return "\n".join(["Reddit search failed:"] + errors)

    # Aggregate basic insights
    by_subreddit: dict[str, dict[str, Any]] = {}
    lines = ["Reddit Search Insights:\n"]
    for r in all_results:
        sr = r.get("subreddit") or "unknown"
        if sr not in by_subreddit:
            by_subreddit[sr] = {"posts": 0, "score_sum": 0, "comments_sum": 0}
        by_subreddit[sr]["posts"] += 1
        by_subreddit[sr]["score_sum"] += int(r.get("score") or 0)
        by_subreddit[sr]["comments_sum"] += int(r.get("num_comments") or 0)

    if by_subreddit:
        lines.append("Subreddit Activity (posts | total score | total comments):")
        for sr, agg in sorted(by_subreddit.items(), key=lambda kv: kv[1]["posts"], reverse=True):
            lines.append(f"- r/{sr}: {agg['posts']} | {agg['score_sum']} | {agg['comments_sum']}")
        lines.append("")

    # Top posts
    top_by_score = sorted(all_results, key=lambda r: int(r.get("score") or 0), reverse=True)[: min(10, len(all_results))]
    if top_by_score:
        lines.append("Top Posts by Score:")
        for i, p in enumerate(top_by_score, start=1):
            lines.append(f"{i}. [{p['title']}]({p['permalink']}) | r/{p['subreddit']} | score {p['score']} | {p['num_comments']} comments")
        lines.append("")

    # Return simple report
    if errors:
        lines.append("Warnings/Errors:")
        lines.extend([f"- {e}" for e in errors])

    return "\n".join(lines)

##########################
# xAI Search Tool Utils
##########################
@tool(description="Search X (formerly Twitter) using the xAI Live Search API.")
async def xai_live_search(
    query: str,
    included_x_handles: Optional[List[str]] = None,
    excluded_x_handles: Optional[List[str]] = None,
    post_favorite_count: Optional[int] = None,
    post_view_count: Optional[int] = None,
    max_search_results: Annotated[int, InjectedToolArg] = 3
) -> str:
    """Perform a live search on X using the xAI API and returns a formatted response.

    Requires XAI_API_KEY environment variable.
    """
    print("\n--- [xai_live_search] Tool Called ---")
    print(f"  - Query: {query}")
    print(f"  - Included Handles: {included_x_handles}")
    print(f"  - Excluded Handles: {excluded_x_handles}")
    print(f"  - Min Favorite Count: {post_favorite_count}")
    print(f"  - Min View Count: {post_view_count}")
    print(f"  - Max Results: {max_search_results}")
    
    try:
        from xai_sdk import Client
        from xai_sdk.chat import user
        from xai_sdk.search import SearchParameters, x_source
        from datetime import datetime, timedelta
    except ImportError:
        return "xai-sdk is not installed. Please `pip install xai-sdk` to use this tool."

    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        return "XAI_API_KEY environment variable not set. This tool is disabled."

    try:
        client = Client(api_key=api_key)

        # Construct x_source with filters
        x_source_params = {}
        if included_x_handles:
            x_source_params["included_x_handles"] = included_x_handles
        if excluded_x_handles:
            x_source_params["excluded_x_handles"] = excluded_x_handles
        if post_favorite_count is not None:
            x_source_params["post_favorite_count"] = post_favorite_count
        if post_view_count is not None:
            x_source_params["post_view_count"] = post_view_count

        # Calculate dynamic date range for the last week
        to_date_obj = datetime.now()
        from_date_obj = to_date_obj - timedelta(days=7)

        # Construct SearchParameters
        search_params = {
            "mode": "on",
            "max_search_results": max_search_results,
            "sources": [x_source(**x_source_params)],
            "from_date": from_date_obj,
            "to_date": to_date_obj,
            "return_citations": True
        }
        
        print(f"\n[xai_live_search] Constructed Search Parameters:\n{search_params}")

        chat = client.chat.create(
            model="grok-4-fast-reasoning",
            search_parameters=SearchParameters(**search_params),
        )

        chat.append(user(query))
        response = await asyncio.to_thread(chat.sample)
        
        print(f"\n[xai_live_search] Raw API Response:\n{response}")

        # Format the output
        output_lines = [f"X Search Results for query: '{query}'\n"]
        output_lines.append("--- Response Content ---")
        output_lines.append(response.content)
        output_lines.append("\n--- Citations ---")
        if response.citations:
            for i, citation in enumerate(response.citations, 1):
                output_lines.append(f"[{i}] {citation}")
        else:
            output_lines.append("No citations provided.")
        
        usage = response.usage
        if usage:
            output_lines.append(f"\nUsage: {usage.num_sources_used} sources used.")

        final_output = "\n".join(output_lines)
        print(f"\n[xai_live_search] Formatted Output:\n{final_output}")
        print("--- [xai_live_search] Tool Finished ---\n")
        return final_output

    except Exception as e:
        import traceback
        print(f"\n--- [xai_live_search] ERROR ---")
        print(f"An error occurred while executing the xAI Live Search tool.")
        print(f"Exception Type: {type(e).__name__}")
        print(f"Exception Details: {e}")
        print("Traceback:")
        traceback.print_exc()
        print("--- [xai_live_search] Tool Failed ---\n")
        return f"An error occurred while using the xAI Live Search tool: {e}"

def _parse_reddit_permalink(permalink: str) -> tuple[Optional[str], Optional[str]]:
    """Extract subreddit and post_id from a Reddit permalink path or URL.

    Accepts values like '/r/sub/comments/POSTID/slug', 'https://reddit.com/r/...', etc.
    Returns (subreddit, post_id) or (None, None) if parsing fails.
    """
    try:
        # Normalize to path only
        if permalink.startswith("http://") or permalink.startswith("https://"):
            try:
                from urllib.parse import urlparse
                path = urlparse(permalink).path
            except Exception:
                path = permalink
        else:
            path = permalink
        parts = [p for p in path.split('/') if p]
        # expect: r/<subreddit>/comments/<post_id>/...
        for i in range(len(parts) - 3):
            if parts[i] == 'r' and parts[i+2] == 'comments':
                return parts[i+1], parts[i+3]
    except Exception:
        pass
    return None, None

@tool(description="Fetch and flatten Reddit comments for a specific post (by permalink or subreddit+post_id)")
async def reddit_fetch_comments(
    permalink: Optional[str] = None,
    subreddit: Optional[str] = None,
    post_id: Optional[str] = None,
    sort: Annotated[Literal["confidence", "top", "new", "controversial", "old", "qa"], InjectedToolArg] = "top",
    max_comments: Annotated[int, InjectedToolArg] = 200,
    max_depth: Annotated[int, InjectedToolArg] = 5,
) -> str:
    """Fetch Reddit comments for a post and return a readable, indented transcript.

    Provide either a full/partial post permalink (preferred) or both subreddit and post_id.
    Limits output by max_comments and max_depth to keep responses manageable.
    """
    import aiohttp

    # Resolve subreddit/post_id if provided via permalink
    if permalink and (not subreddit or not post_id):
        sr, pid = _parse_reddit_permalink(permalink)
        subreddit = subreddit or sr
        post_id = post_id or pid

    if not subreddit or not post_id:
        return (
            "Missing target. Provide a post permalink, or both subreddit and post_id."
        )

    access_token = await _reddit_get_access_token()
    if not access_token:
        return (
            "Reddit access not configured. Set REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET, and "
            "REDDIT_REFRESH_TOKEN in environment."
        )

    user_agent = os.getenv("REDDIT_USER_AGENT", "ValyouuSocialTrends/0.1 (contact: swachhith.b@valyouu.com)")
    headers = {"Authorization": f"bearer {access_token}", "User-Agent": user_agent}

    url = f"https://oauth.reddit.com/r/{subreddit}/comments/{post_id}"
    params = {"sort": sort}

    async with aiohttp.ClientSession() as session:
        async with session.get(url, headers=headers, params=params) as resp:
            if resp.status != 200:
                text = await resp.text()
                return f"Comment fetch error {resp.status}: {text}"
            data = await resp.json()

    try:
        post_listing = data[0]["data"]["children"][0]["data"]
        comments = data[1]["data"]["children"]
    except Exception:
        return "Unexpected Reddit response format while reading comments."

    lines: list[str] = []
    # Post header
    lines.append("--- POST ---")
    lines.append(f"Title: {post_listing.get('title')}")
    lines.append(f"Subreddit: r/{post_listing.get('subreddit')}")
    lines.append(f"Author: u/{post_listing.get('author')}")
    lines.append(f"Score: {post_listing.get('score')}")
    body = (post_listing.get('selftext') or '').strip()
    if body:
        # Trim very long bodies
        snippet = body if len(body) <= 2000 else (body[:2000] + '...')
        lines.append("Body:")
        for bline in snippet.splitlines():
            lines.append(f"  {bline}")
    lines.append("")

    # Comments traversal
    lines.append("--- COMMENTS ---")
    printed = 0

    def _walk(children: list[dict], depth: int):
        nonlocal printed
        if depth > max_depth:
            return
        for child in children:
            if printed >= max_comments:
                return
            kind = child.get("kind")
            if kind == "more":
                # collapsed branch indicator
                lines.append(f"{'  ' * depth}└─ [more replies...]")
                continue
            data = child.get("data", {})
            author = data.get("author", "[deleted]")
            score = data.get("score", 0)
            body = (data.get("body") or "[deleted]").strip()
            lines.append(f"{'  ' * depth}└─ u/{author} (score: {score})")
            for line in body.splitlines():
                if printed >= max_comments:
                    break
                lines.append(f"{'  ' * (depth + 1)}| {line}")
            lines.append("")
            printed += 1
            replies = data.get("replies")
            if replies and isinstance(replies, dict):
                _walk(replies.get("data", {}).get("children", []), depth + 1)

    _walk(comments, 0)

    if printed >= max_comments:
        lines.append(f"[truncated after {max_comments} comments]")

    return "\n".join(lines)

async def summarize_webpage(model: BaseChatModel, webpage_content: str) -> str:
    """Summarize webpage content using AI model with timeout protection.
    
    Args:
        model: The chat model configured for summarization
        webpage_content: Raw webpage content to be summarized
        
    Returns:
        Formatted summary with key excerpts, or original content if summarization fails
    """
    try:
        # Create prompt with current date context
        prompt_content = summarize_webpage_prompt.format(
            webpage_content=webpage_content, 
            date=get_today_str()
        )
        
        # Execute summarization with timeout to prevent hanging
        summary = await asyncio.wait_for(
            model.ainvoke([HumanMessage(content=prompt_content)]),
            timeout=60.0  # 60 second timeout for summarization
        )
        
        # Format the summary with structured sections
        formatted_summary = (
            f"<summary>\n{summary.summary}\n</summary>\n\n"
            f"<key_excerpts>\n{summary.key_excerpts}\n</key_excerpts>"
        )
        
        return formatted_summary
        
    except asyncio.TimeoutError:
        # Timeout during summarization - return original content
        logging.warning("Summarization timed out after 60 seconds, returning original content")
        return webpage_content
    except Exception as e:
        # Other errors during summarization - log and return original content
        logging.warning(f"Summarization failed with error: {str(e)}, returning original content")
        return webpage_content

##########################
# Reflection Tool Utils
##########################

@tool(description="Strategic reflection tool for research planning")
def think_tool(reflection: str) -> str:
    """Tool for strategic reflection on research progress and decision-making.

    Use this tool after each search to analyze results and plan next steps systematically.
    This creates a deliberate pause in the research workflow for quality decision-making.

    When to use:
    - After receiving search results: What key information did I find?
    - Before deciding next steps: Do I have enough to answer comprehensively?
    - When assessing research gaps: What specific information am I still missing?
    - Before concluding research: Can I provide a complete answer now?

    Reflection should address:
    1. Analysis of current findings - What concrete information have I gathered?
    2. Gap assessment - What crucial information is still missing?
    3. Quality evaluation - Do I have sufficient evidence/examples for a good answer?
    4. Strategic decision - Should I continue searching or provide my answer?

    Args:
        reflection: Your detailed reflection on research progress, findings, gaps, and next steps

    Returns:
        Confirmation that reflection was recorded for decision-making
    """
    return f"Reflection recorded: {reflection}"

##########################
# MCP Utils
##########################

async def get_mcp_access_token(
    supabase_token: str,
    base_mcp_url: str,
) -> Optional[Dict[str, Any]]:
    """Exchange Supabase token for MCP access token using OAuth token exchange.
    
    Args:
        supabase_token: Valid Supabase authentication token
        base_mcp_url: Base URL of the MCP server
        
    Returns:
        Token data dictionary if successful, None if failed
    """
    try:
        # Prepare OAuth token exchange request data
        form_data = {
            "client_id": "mcp_default",
            "subject_token": supabase_token,
            "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
            "resource": base_mcp_url.rstrip("/") + "/mcp",
            "subject_token_type": "urn:ietf:params:oauth:token-type:access_token",
        }
        
        # Execute token exchange request
        async with aiohttp.ClientSession() as session:
            token_url = base_mcp_url.rstrip("/") + "/oauth/token"
            headers = {"Content-Type": "application/x-www-form-urlencoded"}
            
            async with session.post(token_url, headers=headers, data=form_data) as response:
                if response.status == 200:
                    # Successfully obtained token
                    token_data = await response.json()
                    return token_data
                else:
                    # Log error details for debugging
                    response_text = await response.text()
                    logging.error(f"Token exchange failed: {response_text}")
                    
    except Exception as e:
        logging.error(f"Error during token exchange: {e}")
    
    return None

async def get_tokens(config: RunnableConfig):
    """Retrieve stored authentication tokens with expiration validation.
    
    Args:
        config: Runtime configuration containing thread and user identifiers
        
    Returns:
        Token dictionary if valid and not expired, None otherwise
    """
    store = get_store()
    
    # Extract required identifiers from config
    thread_id = config.get("configurable", {}).get("thread_id")
    if not thread_id:
        return None
        
    user_id = config.get("metadata", {}).get("owner")
    if not user_id:
        return None
    
    # Retrieve stored tokens
    tokens = await store.aget((user_id, "tokens"), "data")
    if not tokens:
        return None
    
    # Check token expiration
    expires_in = tokens.value.get("expires_in")  # seconds until expiration
    created_at = tokens.created_at  # datetime of token creation
    current_time = datetime.now(timezone.utc)
    expiration_time = created_at + timedelta(seconds=expires_in)
    
    if current_time > expiration_time:
        # Token expired, clean up and return None
        await store.adelete((user_id, "tokens"), "data")
        return None

    return tokens.value

async def set_tokens(config: RunnableConfig, tokens: dict[str, Any]):
    """Store authentication tokens in the configuration store.
    
    Args:
        config: Runtime configuration containing thread and user identifiers
        tokens: Token dictionary to store
    """
    store = get_store()
    
    # Extract required identifiers from config
    thread_id = config.get("configurable", {}).get("thread_id")
    if not thread_id:
        return
        
    user_id = config.get("metadata", {}).get("owner")
    if not user_id:
        return
    
    # Store the tokens
    await store.aput((user_id, "tokens"), "data", tokens)

async def fetch_tokens(config: RunnableConfig) -> dict[str, Any]:
    """Fetch and refresh MCP tokens, obtaining new ones if needed.
    
    Args:
        config: Runtime configuration with authentication details
        
    Returns:
        Valid token dictionary, or None if unable to obtain tokens
    """
    # Try to get existing valid tokens first
    current_tokens = await get_tokens(config)
    if current_tokens:
        return current_tokens
    
    # Extract Supabase token for new token exchange
    supabase_token = config.get("configurable", {}).get("x-supabase-access-token")
    if not supabase_token:
        return None
    
    # Extract MCP configuration
    mcp_config = config.get("configurable", {}).get("mcp_config")
    if not mcp_config or not mcp_config.get("url"):
        return None
    
    # Exchange Supabase token for MCP tokens
    mcp_tokens = await get_mcp_access_token(supabase_token, mcp_config.get("url"))
    if not mcp_tokens:
        return None

    # Store the new tokens and return them
    await set_tokens(config, mcp_tokens)
    return mcp_tokens

def wrap_mcp_authenticate_tool(tool: StructuredTool) -> StructuredTool:
    """Wrap MCP tool with comprehensive authentication and error handling.
    
    Args:
        tool: The MCP structured tool to wrap
        
    Returns:
        Enhanced tool with authentication error handling
    """
    original_coroutine = tool.coroutine
    
    async def authentication_wrapper(**kwargs):
        """Enhanced coroutine with MCP error handling and user-friendly messages."""
        
        def _find_mcp_error_in_exception_chain(exc: BaseException) -> McpError | None:
            """Recursively search for MCP errors in exception chains."""
            if isinstance(exc, McpError):
                return exc
            
            # Handle ExceptionGroup (Python 3.11+) by checking attributes
            if hasattr(exc, 'exceptions'):
                for sub_exception in exc.exceptions:
                    if found_error := _find_mcp_error_in_exception_chain(sub_exception):
                        return found_error
            return None
        
        try:
            # Execute the original tool functionality
            return await original_coroutine(**kwargs)
            
        except BaseException as original_error:
            # Search for MCP-specific errors in the exception chain
            mcp_error = _find_mcp_error_in_exception_chain(original_error)
            if not mcp_error:
                # Not an MCP error, re-raise the original exception
                raise original_error
            
            # Handle MCP-specific error cases
            error_details = mcp_error.error
            error_code = getattr(error_details, "code", None)
            error_data = getattr(error_details, "data", None) or {}
            
            # Check for authentication/interaction required error
            if error_code == -32003:  # Interaction required error code
                message_payload = error_data.get("message", {})
                error_message = "Required interaction"
                
                # Extract user-friendly message if available
                if isinstance(message_payload, dict):
                    error_message = message_payload.get("text") or error_message
                
                # Append URL if provided for user reference
                if url := error_data.get("url"):
                    error_message = f"{error_message} {url}"
                
                raise ToolException(error_message) from original_error
            
            # For other MCP errors, re-raise the original
            raise original_error
    
    # Replace the tool's coroutine with our enhanced version
    tool.coroutine = authentication_wrapper
    return tool

async def load_mcp_tools(
    config: RunnableConfig,
    existing_tool_names: set[str],
) -> list[BaseTool]:
    """Load and configure MCP (Model Context Protocol) tools with authentication.
    
    Args:
        config: Runtime configuration containing MCP server details
        existing_tool_names: Set of tool names already in use to avoid conflicts
        
    Returns:
        List of configured MCP tools ready for use
    """
    configurable = Configuration.from_runnable_config(config)
    
    # Step 1: Handle authentication if required
    if configurable.mcp_config and configurable.mcp_config.auth_required:
        mcp_tokens = await fetch_tokens(config)
    else:
        mcp_tokens = None
    
    # Step 2: Validate configuration requirements
    config_valid = (
        configurable.mcp_config and 
        configurable.mcp_config.url and 
        configurable.mcp_config.tools and 
        (mcp_tokens or not configurable.mcp_config.auth_required)
    )
    
    if not config_valid:
        return []
    
    # Step 3: Set up MCP server connection
    server_url = configurable.mcp_config.url.rstrip("/") + "/mcp"
    
    # Configure authentication headers if tokens are available
    auth_headers = None
    if mcp_tokens:
        auth_headers = {"Authorization": f"Bearer {mcp_tokens['access_token']}"}
    
    mcp_server_config = {
        "server_1": {
            "url": server_url,
            "headers": auth_headers,
            "transport": "streamable_http"
        }
    }
    # TODO: When Multi-MCP Server support is merged in OAP, update this code
    
    # Step 4: Load tools from MCP server
    try:
        client = MultiServerMCPClient(mcp_server_config)
        available_mcp_tools = await client.get_tools()
    except Exception:
        # If MCP server connection fails, return empty list
        return []
    
    # Step 5: Filter and configure tools
    configured_tools = []
    for mcp_tool in available_mcp_tools:
        # Skip tools with conflicting names
        if mcp_tool.name in existing_tool_names:
            warnings.warn(
                f"MCP tool '{mcp_tool.name}' conflicts with existing tool name - skipping"
            )
            continue
        
        # Only include tools specified in configuration
        if mcp_tool.name not in set(configurable.mcp_config.tools):
            continue
        
        # Wrap tool with authentication handling and add to list
        enhanced_tool = wrap_mcp_authenticate_tool(mcp_tool)
        configured_tools.append(enhanced_tool)
    
    return configured_tools


##########################
# Tool Utils
##########################

async def get_search_tool(search_api: SearchAPI):
    """Configure and return search tools based on the specified API provider.
    
    Args:
        search_api: The search API provider to use (Anthropic, OpenAI, Tavily, or None)
        
    Returns:
        List of configured search tool objects for the specified provider
    """
    if search_api == SearchAPI.ANTHROPIC:
        # Anthropic's native web search with usage limits
        return [{
            "type": "web_search_20250305", 
            "name": "web_search", 
            "max_uses": 5
        }]
        
    elif search_api == SearchAPI.OPENAI:
        # OpenAI's web search preview functionality
        return [{"type": "web_search_preview"}]
        
    elif search_api == SearchAPI.TAVILY:
        # Configure Tavily search tool with metadata
        search_tool = tavily_search
        search_tool.metadata = {
            **(search_tool.metadata or {}), 
            "type": "search", 
            "name": "web_search"
        }
        return [search_tool]
        
    elif search_api == SearchAPI.REDDIT:
        # Reddit search and comments tools
        search_tool = reddit_search
        search_tool.metadata = {
            **(search_tool.metadata or {}),
            "type": "search",
            "name": "reddit_search"
        }
        comments_tool = reddit_fetch_comments
        comments_tool.metadata = {
            **(comments_tool.metadata or {}),
            "type": "comments",
            "name": "reddit_fetch_comments"
        }
        return [search_tool, comments_tool]
    elif search_api == SearchAPI.XAI:
        # XAI search tool
        search_tool = xai_live_search
        search_tool.metadata = {
            **(search_tool.metadata or {}),
            "type": "search",
            "name": "xai_live_search"
        }
        return [search_tool]
    elif search_api == SearchAPI.NONE:
        # No search functionality configured
        return []
        
    # Default fallback for unknown search API types
    return []
    
async def get_all_tools(config: RunnableConfig):
    """Assemble complete toolkit including research, search, and MCP tools.
    
    Args:
        config: Runtime configuration specifying search API and MCP settings
        
    Returns:
        List of all configured and available tools for research operations
    """
    # Start with core research tools (no reflection tool; Reddit-only flow)
    tools = [tool(ResearchComplete)]
    
    # Add configured search tools
    configurable = Configuration.from_runnable_config(config)
    
    # Get the list of configured search APIs
    search_apis_config = configurable.search_api or []
    if not isinstance(search_apis_config, list):
        search_apis_config = [search_apis_config]

    # Load tools for each configured search API
    for api_config in search_apis_config:
        search_api_enum = SearchAPI(get_config_value(api_config))
        search_tools = await get_search_tool(search_api_enum)
        tools.extend(search_tools)
    
    # Track existing tool names to prevent conflicts
    existing_tool_names = {
        tool.name if hasattr(tool, "name") else tool.get("name", "web_search") 
        for tool in tools
    }
    
    # Add MCP tools if configured
    mcp_tools = await load_mcp_tools(config, existing_tool_names)
    tools.extend(mcp_tools)
    
    return tools

def get_notes_from_tool_calls(messages: list[MessageLikeRepresentation]):
    """Extract notes from tool call messages."""
    return [tool_msg.content for tool_msg in filter_messages(messages, include_types="tool")]

##########################
# API Key Utils
##########################

##########################
# Model Provider Native Websearch Utils
##########################

def anthropic_websearch_called(response):
    """Detect if Anthropic's native web search was used in the response.
    
    Args:
        response: The response object from Anthropic's API
        
    Returns:
        True if web search was called, False otherwise
    """
    try:
        # Navigate through the response metadata structure
        usage = response.response_metadata.get("usage")
        if not usage:
            return False
        
        # Check for server-side tool usage information
        server_tool_use = usage.get("server_tool_use")
        if not server_tool_use:
            return False
        
        # Look for web search request count
        web_search_requests = server_tool_use.get("web_search_requests")
        if web_search_requests is None:
            return False
        
        # Return True if any web search requests were made
        return web_search_requests > 0
        
    except (AttributeError, TypeError):
        # Handle cases where response structure is unexpected
        return False

def openai_websearch_called(response):
    """Detect if OpenAI's web search functionality was used in the response.
    
    Args:
        response: The response object from OpenAI's API
        
    Returns:
        True if web search was called, False otherwise
    """
    # Check for tool outputs in the response metadata
    tool_outputs = response.additional_kwargs.get("tool_outputs")
    if not tool_outputs:
        return False
    
    # Look for web search calls in the tool outputs
    for tool_output in tool_outputs:
        if tool_output.get("type") == "web_search_call":
            return True
    
    return False


##########################
# Token Limit Exceeded Utils
##########################

def is_token_limit_exceeded(exception: Exception, model_name: str = None) -> bool:
    """Determine if an exception indicates a token/context limit was exceeded.
    
    Args:
        exception: The exception to analyze
        model_name: Optional model name to optimize provider detection
        
    Returns:
        True if the exception indicates a token limit was exceeded, False otherwise
    """
    error_str = str(exception).lower()
    
    # Step 1: Determine provider from model name if available
    provider = None
    if model_name:
        model_str = str(model_name).lower()
        if model_str.startswith('openai:'):
            provider = 'openai'
        elif model_str.startswith('anthropic:'):
            provider = 'anthropic'
        elif model_str.startswith('gemini:') or model_str.startswith('google:'):
            provider = 'gemini'
        elif model_str.startswith('xai:'): # Assuming a future convention
            provider = 'xai'
    
    # Step 2: Check provider-specific token limit patterns
    if provider == 'openai':
        return _check_openai_token_limit(exception, error_str)
    elif provider == 'anthropic':
        return _check_anthropic_token_limit(exception, error_str)
    elif provider == 'gemini':
        return _check_gemini_token_limit(exception, error_str)
    
    # Step 3: If provider unknown, check all providers
    return (
        _check_openai_token_limit(exception, error_str) or
        _check_anthropic_token_limit(exception, error_str) or
        _check_gemini_token_limit(exception, error_str)
    )

def _check_openai_token_limit(exception: Exception, error_str: str) -> bool:
    """Check if exception indicates OpenAI token limit exceeded."""
    # Analyze exception metadata
    exception_type = str(type(exception))
    class_name = exception.__class__.__name__
    module_name = getattr(exception.__class__, '__module__', '')
    
    # Check if this is an OpenAI exception
    is_openai_exception = (
        'openai' in exception_type.lower() or 
        'openai' in module_name.lower()
    )
    
    # Check for typical OpenAI token limit error types
    is_request_error = class_name in ['BadRequestError', 'InvalidRequestError']
    
    if is_openai_exception and is_request_error:
        # Look for token-related keywords in error message
        token_keywords = ['token', 'context', 'length', 'maximum context', 'reduce']
        if any(keyword in error_str for keyword in token_keywords):
            return True
    
    # Check for specific OpenAI error codes
    if hasattr(exception, 'code') and hasattr(exception, 'type'):
        error_code = getattr(exception, 'code', '')
        error_type = getattr(exception, 'type', '')
        
        if (error_code == 'context_length_exceeded' or
            error_type == 'invalid_request_error'):
            return True
    
    return False

def _check_anthropic_token_limit(exception: Exception, error_str: str) -> bool:
    """Check if exception indicates Anthropic token limit exceeded."""
    # Analyze exception metadata
    exception_type = str(type(exception))
    class_name = exception.__class__.__name__
    module_name = getattr(exception.__class__, '__module__', '')
    
    # Check if this is an Anthropic exception
    is_anthropic_exception = (
        'anthropic' in exception_type.lower() or 
        'anthropic' in module_name.lower()
    )
    
    # Check for Anthropic-specific error patterns
    is_bad_request = class_name == 'BadRequestError'
    
    if is_anthropic_exception and is_bad_request:
        # Anthropic uses specific error messages for token limits
        if 'prompt is too long' in error_str:
            return True
    
    return False

def _check_gemini_token_limit(exception: Exception, error_str: str) -> bool:
    """Check if exception indicates Google/Gemini token limit exceeded."""
    # Analyze exception metadata
    exception_type = str(type(exception))
    class_name = exception.__class__.__name__
    module_name = getattr(exception.__class__, '__module__', '')
    
    # Check if this is a Google/Gemini exception
    is_google_exception = (
        'google' in exception_type.lower() or 
        'google' in module_name.lower()
    )
    
    # Check for Google-specific resource exhaustion errors
    is_resource_exhausted = class_name in [
        'ResourceExhausted', 
        'GoogleGenerativeAIFetchError'
    ]
    
    if is_google_exception and is_resource_exhausted:
        return True
    
    # Check for specific Google API resource exhaustion patterns
    if 'google.api_core.exceptions.resourceexhausted' in exception_type.lower():
        return True
    
    return False

# NOTE: This may be out of date or not applicable to your models. Please update this as needed.
MODEL_TOKEN_LIMITS = {
    "openai:gpt-4.1-mini": 1047576,
    "openai:gpt-4.1-nano": 1047576,
    "openai:gpt-4.1": 1047576,
    "openai:gpt-4o-mini": 128000,
    "openai:gpt-4o": 128000,
    "openai:o4-mini": 200000,
    "openai:o3-mini": 200000,
    "openai:o3": 200000,
    "openai:o3-pro": 200000,
    "openai:o1": 200000,
    "openai:o1-pro": 200000,
    "anthropic:claude-opus-4": 200000,
    "anthropic:claude-sonnet-4": 200000,
    "anthropic:claude-3-7-sonnet": 200000,
    "anthropic:claude-3-5-sonnet": 200000,
    "anthropic:claude-3-5-haiku": 200000,
    "google:gemini-1.5-pro": 2097152,
    "google:gemini-1.5-flash": 1048576,
    "google:gemini-pro": 32768,
    "cohere:command-r-plus": 128000,
    "cohere:command-r": 128000,
    "cohere:command-light": 4096,
    "cohere:command": 4096,
    "mistral:mistral-large": 32768,
    "mistral:mistral-medium": 32768,
    "mistral:mistral-small": 32768,
    "mistral:mistral-7b-instruct": 32768,
    "ollama:codellama": 16384,
    "ollama:llama2:70b": 4096,
    "ollama:llama2:13b": 4096,
    "ollama:llama2": 4096,
    "ollama:mistral": 32768,
    "bedrock:us.amazon.nova-premier-v1:0": 1000000,
    "bedrock:us.amazon.nova-pro-v1:0": 300000,
    "bedrock:us.amazon.nova-lite-v1:0": 300000,
    "bedrock:us.amazon.nova-micro-v1:0": 128000,
    "bedrock:us.anthropic.claude-3-7-sonnet-20250219-v1:0": 200000,
    "bedrock:us.anthropic.claude-sonnet-4-20250514-v1:0": 200000,
    "bedrock:us.anthropic.claude-opus-4-20250514-v1:0": 200000,
    "anthropic.claude-opus-4-1-20250805-v1:0": 200000
}

def get_model_token_limit(model_string):
    """Look up the token limit for a specific model.
    
    Args:
        model_string: The model identifier string to look up
        
    Returns:
        Token limit as integer if found, None if model not in lookup table
    """
    # Search through known model token limits
    for model_key, token_limit in MODEL_TOKEN_LIMITS.items():
        if model_key in model_string:
            return token_limit
    
    # Model not found in lookup table
    return None

def remove_up_to_last_ai_message(messages: list[MessageLikeRepresentation]) -> list[MessageLikeRepresentation]:
    """Truncate message history by removing up to the last AI message.
    
    This is useful for handling token limit exceeded errors by removing recent context.
    
    Args:
        messages: List of message objects to truncate
        
    Returns:
        Truncated message list up to (but not including) the last AI message
    """
    # Search backwards through messages to find the last AI message
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], AIMessage):
            # Return everything up to (but not including) the last AI message
            return messages[:i]
    
    # No AI messages found, return original list
    return messages

##########################
# Misc Utils
##########################

def get_today_str() -> str:
    """Get current date formatted for display in prompts and outputs.
    
    Returns:
        Human-readable date string in format like 'Mon Jan 15, 2024'
    """
    now = datetime.now()
    return f"{now:%a} {now:%b} {now.day}, {now:%Y}"

def get_config_value(value):
    """Extract value from configuration, handling enums and None values."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    elif isinstance(value, dict):
        return value
    else:
        return value.value

def get_api_key_for_model(model_name: str, config: RunnableConfig):
    """Get API key for a specific model from environment or config."""
    should_get_from_config = os.getenv("GET_API_KEYS_FROM_CONFIG", "false")
    model_name = model_name.lower()
    if should_get_from_config.lower() == "true":
        api_keys = config.get("configurable", {}).get("apiKeys", {})
        if not api_keys:
            return None
        if model_name.startswith("openai:"):
            return api_keys.get("OPENAI_API_KEY")
        elif model_name.startswith("anthropic:"):
            return api_keys.get("ANTHROPIC_API_KEY")
        elif model_name.startswith("google") or model_name.startswith("gemini"):
            return api_keys.get("GOOGLE_API_KEY")
        elif model_name.startswith("xai:"):
            return api_keys.get("XAI_API_KEY")
        return None
    else:
        if model_name.startswith("openai:"): 
            return os.getenv("OPENAI_API_KEY")
        elif model_name.startswith("anthropic:"):
            return os.getenv("ANTHROPIC_API_KEY")
        elif model_name.startswith("google") or model_name.startswith("gemini"):
            return os.getenv("GOOGLE_API_KEY")
        elif model_name.startswith("xai:"):
            return os.getenv("XAI_API_KEY")
        return None

def get_xai_api_key(config: RunnableConfig):
    """Get XAI API key from environment or config."""
    should_get_from_config = os.getenv("GET_API_KEYS_FROM_CONFIG", "false")
    if should_get_from_config.lower() == "true":
        api_keys = config.get("configurable", {}).get("apiKeys", {})
        if not api_keys:
            return None
        return api_keys.get("XAI_API_KEY")
    else:
        return os.getenv("XAI_API_KEY")

def get_tavily_api_key(config: RunnableConfig):
    """Get Tavily API key from environment or config."""
    should_get_from_config = os.getenv("GET_API_KEYS_FROM_CONFIG", "false")
    if should_get_from_config.lower() == "true":
        api_keys = config.get("configurable", {}).get("apiKeys", {})
        if not api_keys:
            return None
        return api_keys.get("TAVILY_API_KEY")
    else:
        return os.getenv("TAVILY_API_KEY")
