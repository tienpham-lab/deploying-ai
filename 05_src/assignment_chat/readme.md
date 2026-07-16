# Delta — Climate & Environment AI Assistant

**Assignment 2 | Deploying AI | Data Sciences Institute, University of Toronto**

---

## Overview

Delta is a conversational AI assistant specializing in climate change, environmental science, and sustainability. It combines three backend services with a Gradio chat interface, persistent memory, and guardrails to create an engaging and informative climate companion.

The assistant's personality is knowledgeable but approachable — designed to explain complex climate science in plain language, with particular depth on Vietnam, the Mekong Delta, and Southeast Asia.

---

## Services

### Service 1: Weather API (Open-Meteo)

**Backend:** [Open-Meteo](https://open-meteo.com/) — free, open-source, no API key required.

**How it works:**
1. User asks about weather in a specific city (e.g., "What's the weather in Hanoi?")
2. The system geocodes the city using Open-Meteo's Geocoding API
3. Current weather and a 3-day forecast are fetched from the Forecast API
4. Raw API output is **transformed** into a natural language summary with climate context — not returned verbatim

**What it returns:** Current temperature, conditions, humidity, wind, precipitation, 3-day forecast, and a contextual note about climate implications (e.g., heat stress, heavy precipitation, extreme cold).

**Intent detection:** The app detects weather queries using regex patterns matching phrases like "weather in [city]", "temperature in [city]", "how hot is it in [city]".

---

### Service 2: Semantic Query (ChromaDB)

**Backend:** ChromaDB with file persistence (`./chroma_db/`), embedded using OpenAI `text-embedding-3-small`.

**Dataset:** A curated set of **32 climate knowledge passages** covering:
- Sea level rise (global)
- Mekong Delta vulnerability, saltwater intrusion, displacement
- Climate-induced migration and youth education disruption
- Extreme weather events and Vietnam's typhoon exposure
- Temperature trends and greenhouse gas emissions
- Biodiversity and coral reef loss
- Green energy transition (global and Vietnam-specific)
- Climate policy (Paris Agreement, Loss and Damage, Vietnam's net-zero pledge)
- Climate adaptation strategies (mangroves, floating rice, early warning systems)

**Embedding process:**
- Each passage was embedded using `text-embedding-3-small` via ChromaDB's `OpenAIEmbeddingFunction`
- Stored with metadata (`topic`, `region`) for filtering
- Cosine similarity used for retrieval (`hnsw:space: cosine`)
- Top 3 results retrieved per query and passed to the LLM as RAG context

**To rebuild the database:** Run `python prepare_database.py` once before launching the app. The `chroma_db/` directory is persisted and reused across sessions.

**Intent detection:** Knowledge base queries are triggered by conceptual question patterns ("what is", "explain", "how does") or topic keywords (mekong, displacement, emissions, coral reef, etc.).

---

### Service 3: Web Search (Tavily)

**Backend:** [Tavily Search API](https://tavily.com/) via `langchain-tavily`, using the `TAVILY_API_KEY` from `.secrets`.

**How it works:**
1. User asks about recent or current climate events (e.g., "What's the latest on COP30?")
2. The system detects recency signals ("latest", "recent", "2025", "news", "today")
3. Tavily retrieves up to 3 current web results
4. Results are passed to the LLM as context for synthesis — not returned verbatim
5. The LLM produces a coherent, attributed summary

**Justification for simple (non-agentic) search:** A single-step web search is appropriate here because climate news queries typically have a direct answer retrievable in one search. Agentic multi-step search would be warranted for complex research tasks (e.g., "compare climate policies across 5 countries"), which is out of scope for this assignment.

---

## User Interface

**Framework:** Gradio `ChatInterface` with `type="messages"` for proper conversation history management.

**Personality:** Delta presents as a knowledgeable, empathetic, and solutions-oriented climate specialist. Responses are evidence-based, regionally aware (with depth on Vietnam and Southeast Asia), and accessible to non-expert users.

**Memory:** Conversation history is maintained across turns via LangChain message objects (`HumanMessage`, `AIMessage`, `SystemMessage`). The full history is passed to the LLM on each turn.

**Memory management for long conversations:** The app implements a sliding window strategy (`MAX_HISTORY_TURNS = 10`), keeping only the 10 most recent exchanges to prevent context window overflow. This is a deliberate tradeoff: older context is dropped, but the conversation remains coherent for typical use cases. A more sophisticated approach (e.g., summarization of older turns) was considered but not implemented, as it exceeded the scope of the simplified implementation goal.

---

## Guardrails

**Input guardrails** (`guardrails.py`):
- **System prompt protection:** Regex patterns detect attempts to reveal, repeat, or modify the system prompt (e.g., "ignore previous instructions", "what is your system prompt", "jailbreak"). Blocked with a polite redirect.
- **Restricted topics:**
  - 🐾 **Cats and dogs** — detected via pet-related vocabulary
  - ♈ **Horoscopes and zodiac signs** — detected via astrology terms and sign names
  - 🎵 **Taylor Swift** — detected via name, albums, and fan terminology

**Output guardrails:** A second check scans the LLM's response for restricted topic patterns, in case the model generates restricted content despite instructions.

---

## Project Structure

```
assignment_chat/
├── app.py                  # Main Gradio app
├── prepare_database.py     # Run once to build ChromaDB
├── guardrails.py           # Input + output guardrails
├── readme.md               # This file
├── chroma_db/              # Persisted ChromaDB (generated by prepare_database.py)
└── services/
    ├── __init__.py
    ├── weather_service.py  # Service 1: Open-Meteo API
    ├── semantic_service.py # Service 2: ChromaDB semantic search
    └── search_service.py   # Service 3: Tavily web search
```

---

## Setup & Running

1. Ensure `.secrets` exists in `05_src/` with:
   ```
   OPENAI_API_KEY=<your key>
   TAVILY_API_KEY=<your key>
   ```

2. Build the ChromaDB knowledge base (run once):
   ```bash
   cd 05_src/assignment_chat
   python prepare_database.py
   ```

3. Launch the app:
   ```bash
   python app.py
   ```

4. Open the Gradio interface in your browser (default: `http://localhost:7860`)

---

## Design Decisions

- **Open-Meteo over OpenWeatherMap:** Open-Meteo is fully free with no API key, reducing setup friction and API cost.
- **Curated dataset over large corpus:** A hand-crafted 32-passage dataset ensures high relevance to the climate/Vietnam focus, stays well under the 40 MB limit, and avoids the need for heavy preprocessing.
- **Simple web search (not agentic):** One Tavily call per query is sufficient for current climate news without the latency and complexity cost of multi-step agentic search.
- **Sliding window memory:** Keeps implementation simple while preventing context overflow. Appropriate for the assignment's scope.
- **Regex intent detection:** Lightweight and interpretable. A classifier would be more robust but adds unnecessary complexity for a three-service system.
