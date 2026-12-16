# LangGraph Chatbot with Long-Term Memory

A fully local Streamlit chatbot built on LangGraph and Ollama. It supports tools, PDF Q&A (RAG), persistent chat history, and **long-term per-user memory** that carries across conversations.

## Features

- **Local LLM and embeddings** via Ollama (`qwen2.5:7b`, `nomic-embed-text`)
- **Tools:** DuckDuckGo web search, stock price (Alpha Vantage), calculator, and optional MCP expense tracker
- **PDF RAG:** upload a PDF per chat, indexed with FAISS and queried through `rag_tool`
- **Persistent chat history:** SQLite checkpointer (`chatbot.db`), with auto-generated and renamable chat titles
- **Long-term memory:** facts about the user (name, projects, preferences) are extracted and stored in `memory.db`, then used to personalize replies in every chat

## Project structure

| File | Purpose |
|---|---|
| `langgraph_backend.py` | Graph, tools, memory store, memory extraction, helpers |
| `langgraph_frontend.py` | Streamlit UI (chats, PDF upload, memory panel) |
| `chatbot.db` | Created at runtime: chat checkpoints and titles |
| `memory.db` | Created at runtime: long-term user memories |

## Setup

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text

python -m pip install -U langchain-ollama langchain-community langchain-text-splitters \
    langgraph langgraph-checkpoint-sqlite aiosqlite faiss-cpu pypdf \
    duckduckgo-search python-dotenv requests streamlit fastmcp

streamlit run streamlit_rag_frontend.py
```

Optional `.env`:

```
ALPHAVANTAGE_API_KEY=...   # enables get_stock_price
ENABLE_MCP=0               # 0 skips the MCP expense tracker
OLLAMA_URL=http://localhost:11434
MEMORY_DEBUG=1             # 0 silences [memory] debug logs
```

## How memory works

Graph flow:

```
START -> remember -> chat_node <-> tools -> END
```

1. **`remember` node** runs on every user message. A small structured-output LLM call reads the latest message plus the existing memories and returns new, atomic facts (`MemoryDecision` / `MemoryItem`). If the default structured-output mode fails, it retries with `function_calling`.
2. **Deduplication** happens twice: the model flags `is_new`, and the code also skips any memory whose normalized text already exists.
3. **Storage:** memories are saved in `AsyncSqliteStore` (`memory.db`) under the namespace `("user", <user_id>, "details")`.
4. **`chat_node`** reads the user's memories and puts them at the start of the system prompt, so the model can address the user by name and use known context.
5. **Scope:** memory is keyed by `user_id`, not `thread_id`, so it is shared across all chats, while chat history stays per thread.

The `remember` node never breaks the chat: if extraction fails, the error is logged and the turn continues.

### Why `user_id` matters

The frontend passes the same `user_id` in every request:

```python
USER_ID = "u1"
CONFIG = {"configurable": {"thread_id": current_thread, "user_id": USER_ID}}
```

If it differs between chats, each chat reads a different memory namespace and appears to "forget".

## Memory UI

The sidebar has a **🧠 What I remember** panel that lists stored memories, lets you delete one (✕), and has a **Clear all memory** button.

Helper functions in the backend: `get_user_memories()`, `delete_user_memory()`, `clear_user_memories()`.

## Testing memory

1. In chat 1, say: `Hi, my name is Nitish`.
2. The terminal should print `[memory] saved: ...`, and the fact appears in the sidebar panel.
3. Click **New Chat** and ask: `What's my name?`.

You can also inspect the database directly:

```bash
sqlite3 memory.db "select prefix, key, value from store;"
```

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| Nothing saved, `extraction failed` in terminal | The 7B model failed structured output; check the `[memory]` logs or use a larger extraction model |
| Memory saved but a new chat forgets it | `user_id` differs between chats, or Streamlit wasn't restarted after the code change |
| `ImportError` on startup | Backend file isn't named `langgraph_rag_backend.py` |
| Memory in prompt but ignored | Small model ignoring context; make the memory instruction in `MEMORY_SYSTEM_ADDON` more direct |
| `database is locked` | Keep the checkpointer and memory store in separate DB files (already the default) |

## Notes and limitations

- Extraction runs before each reply, which adds latency with a local 7B model.
- Memory lookup is a plain list (up to 100 items per user). For large memories, add semantic search by configuring the store with an embeddings index.
- To use Postgres instead of SQLite, swap `AsyncSqliteStore` for `AsyncPostgresStore` (requires a running Postgres server and `psycopg`).
