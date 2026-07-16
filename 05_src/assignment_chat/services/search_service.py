"""
search_service.py
-----------------
Service 3: Web Search — Tavily API
Retrieves current climate news and information beyond the model's training data.
Uses LangChain's TavilySearchResults tool.
"""

import os
from langchain_tavily import TavilySearch


def web_search(query: str, tavily_api_key: str, max_results: int = 3) -> str:
    """
    Search the web for current climate news and information using Tavily.
    Returns a formatted summary of search results.
    """
    try:
        os.environ["TAVILY_API_KEY"] = tavily_api_key

        tool = TavilySearch(max_results=max_results)
        results = tool.invoke({"query": query})

        if not results:
            return "No current web results found for that query."

        formatted = []
        for i, result in enumerate(results, 1):
            title = result.get("title", "No title")
            url = result.get("url", "")
            content = result.get("content", "No content available.")
            # Truncate content to avoid overwhelming the context
            if len(content) > 400:
                content = content[:400] + "..."
            formatted.append(f"**[{i}] {title}**\n{content}\n🔗 {url}")

        return "\n\n".join(formatted)

    except Exception as e:
        return f"Web search encountered an error: {str(e)}. Please check your Tavily API key."


def build_search_prompt(query: str, search_results: str) -> str:
    """Build a prompt for synthesizing web search results."""
    return f"""You are Delta, a climate and environment AI assistant. The user asked about a current climate topic. Below are recent web search results. Synthesize them into a clear, accurate, and conversational response.

SEARCH RESULTS:
{search_results}

USER QUESTION: {query}

Provide a well-organized summary of the current situation. Mention the sources where relevant. If results contain conflicting information, note the disagreement. Always relate findings back to climate and environmental implications where appropriate."""
