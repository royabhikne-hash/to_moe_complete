TO-MoE — Web Search & Scraping

Quick start

1. Activate virtualenv and install deps:

```powershell
& ".venv\Scripts\pip.exe" install -r to_moe_final/requirements.txt
```

2. Run the interactive REPL:

```powershell
& ".venv\Scripts\python.exe" to_moe_final/main.py
```

3. Use the web search command:

```
web search <query>
```

The REPL will confirm before performing external web requests and will ask whether to store summaries into the semantic cache.

Environment variables

- `SERPAPI_API_KEY` or `SERPAPI_KEY` — optional SerpAPI provider key
- `SERPER_API_KEY` — optional Serper provider key
- `OPENROUTER_API_KEY` — optional LLM provider key used by `llm_factory`
- `HF_TOKEN` — optional HuggingFace token for faster model downloads

Notes

- DuckDuckGo (`duckduckgo_search`) is the preferred fallback when no provider key is set.
- `fetch_url()` respects `robots.txt` by default; adjust `_allowed_by_robots()` only if you have explicit permission.
- Summarization uses your configured LLM; if no API is available, a short extractive fallback is used.
