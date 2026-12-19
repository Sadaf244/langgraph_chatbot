# LangGraph Chatbot with Long-Term Memory

A fully local, multi-tool AI chatbot built with **LangGraph**, **Ollama** and **Streamlit**. It remembers users across conversations, answers questions about uploaded PDFs, searches the web, and can connect to external tools through MCP. No cloud LLM is required.

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Configuration](#configuration)
- [Usage](#usage)
- [How Long-Term Memory Works](#how-long-term-memory-works)
- [Tools](#tools)
- [Data and Privacy](#data-and-privacy)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Roadmap](#roadmap)

---

## Features

| Feature | Description |
|---|---|
| **Fully local** | Chat model and embeddings run on your machine through Ollama |
| **Long-term memory** | Extracts facts about the user (name, projects, preferences) and reuses them in every future chat |
| **Memory manager** | Sidebar panel to view, delete, or clear what the bot remembers |
| **PDF Q&A (RAG)** | Upload a PDF per chat; answers are grounded in its content using FAISS retrieval |
| **Multiple chats** | Create, switch between, and rename conversations; titles are auto-generated |
| **Persistent history** | Conversations survive restarts via a SQLite checkpointer |
| **Tool calling** | Web search, stock prices, and a calculator, chosen by the model when needed |
| **MCP integration** | Optional connection to an MCP server (expense tracker) with OAuth |
| **Streaming UI** | Token-by-token responses with live tool-usage status |

---

## Architecture

```mermaid
flowchart LR
    U[User message] --> R[remember node]
    R -->|extract and save facts| M[(memory.db)]
    R --> C[chat_node]
    M -->|load memories| C
    C -->|tool call needed| T[tools]
    T --> C
    C -->|final answer| E[End]
    C <--> H[(chatbot.db<br/>chat history)]
```

**Graph flow:** `START → remember → chat_node ⇄ tools → END`

- **`remember`** runs before every reply. It extracts new facts from the user's message and stores them.
- **`chat_node`** loads the user's memories into the system prompt, then answers or requests a tool call.
- **`tools`** executes the requested tool and returns the result to `chat_node`.

Two separate SQLite databases are used on purpose:

- `chatbot.db` holds per-thread conversation checkpoints and chat titles.
- `memory.db` holds per-user long-term memories, shared across all threads.

---

## Tech Stack

- **Orchestration:** [LangGraph](https://github.com/langchain-ai/langgraph), LangChain
- **LLM and embeddings:** [Ollama](https://ollama.com) (`qwen2.5:7b`, `nomic-embed-text`)
- **UI:** Streamlit
- **Storage:** SQLite (`aiosqlite`, `AsyncSqliteSaver`, `AsyncSqliteStore`)
- **RAG:** FAISS, PyPDF, `RecursiveCharacterTextSplitter`
- **Tools:** DuckDuckGo Search, Alpha Vantage API, FastMCP client

---

## Project Structure

```
.
├── langgraph_backend.py    # Graph, tools, memory store, memory extraction, helpers
├── langgraph_frontend.py   # Streamlit UI (chats, PDF upload, memory panel)
├── requirements.txt        # Python dependencies
└── README.md
```

Files created at runtime and **not committed**: `.env`, `chatbot.db`, `memory.db`, and their `-shm` / `-wal` companions.

---

## Getting Started

### Prerequisites

- Python 3.10 or newer
- [Ollama](https://ollama.com/download) installed and running
- Enough RAM/VRAM for a 7B model (roughly 8 GB or more recommended)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/Sadaf244/langgraph_chatbot.git
cd langgraph_chatbot

# 2. Create and activate a virtual environment
python -m venv venv
# Windows (PowerShell)
venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the models
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

### Run

```bash
streamlit run langgraph_frontend.py
```

The app opens at `http://localhost:8501`.

---

## Configuration

Create a `.env` file in the project root. All values are optional.

```env
ALPHAVANTAGE_API_KEY=your_key_here   # enables the stock price tool
ENABLE_MCP=0                         # 0 = skip the MCP expense tracker
OLLAMA_URL=http://localhost:11434    # change if Ollama runs elsewhere
MEMORY_DEBUG=1                       # 0 = silence [memory] debug logs
```

Other settings can be changed directly in `langgraph_backend.py`:

| Setting | Default | Purpose |
|---|---|---|
| Chat model | `qwen2.5:7b` | Main assistant and memory extractor |
| Embedding model | `nomic-embed-text` | PDF retrieval |
| `MEMORY_DB` | `memory.db` | Long-term memory file |
| `MAX_MEMORIES` | `100` | Max memories loaded per user |
| `MCP_URL` | project-specific | Replace with your own MCP server |

In `langgraph_frontend.py`, `USER_ID = "u1"` controls whose memory is used. Replace it with a real login or user ID for multi-user setups.

---

## Usage

1. **Chat:** type a message. Responses stream in, and tool usage is shown in a status box.
2. **New chat:** click **New Chat**. Your memories carry over; the conversation history does not.
3. **Switch chats:** pick any conversation under **My Conversations**.
4. **Rename:** use the **Rename Chat** expander.
5. **Ask about a PDF:** upload a file in the sidebar, then ask about it. Each PDF belongs to the chat it was uploaded in.
6. **Manage memory:** open **What I remember** to see stored facts, delete one with the ✕ button, or clear all.

**Quick memory test**

1. In chat 1, say: `Hi, my name is Nitish and I teach AI on YouTube`.
2. Open **New Chat** and ask: `What's my name?`.
3. The bot should answer from memory.

---

## How Long-Term Memory Works

1. **Extraction.** Before each reply, the `remember` node sends the latest user message and the existing memories to a structured-output LLM call. It returns atomic facts as `MemoryItem(text, is_new)`.
2. **Deduplication.** A fact is saved only if the model marks it `is_new` and its normalized text is not already stored.
3. **Storage.** Facts are saved in `AsyncSqliteStore` under the namespace `("user", <user_id>, "details")`.
4. **Retrieval.** `chat_node` loads the user's facts and places them at the start of the system prompt, so the model can personalize replies using only what the user has actually said.
5. **Scope.** Memory is keyed by `user_id`, not `thread_id`, so it is shared across all chats.

Design choices worth knowing:

- Extraction uses a separate model instance tagged `nostream`, so it never leaks into the streamed reply.
- If the default structured-output mode fails on a small local model, it retries with `function_calling`.
- A failure in memory extraction is logged and never interrupts the chat.

---

## Tools

| Tool | Purpose |
|---|---|
| `search_tool` | Web search via DuckDuckGo |
| `get_stock_price` | Latest quote from Alpha Vantage (needs `ALPHAVANTAGE_API_KEY`) |
| `calculator` | add, sub, mul, div, mod with error handling |
| `rag_tool` | Retrieves relevant chunks from the PDF uploaded to the current chat |
| MCP tools | Loaded from the configured MCP server (expense tracker); first run opens a browser for OAuth |

---

## Data and Privacy

- Chat, embeddings, and memory all stay on your machine. No conversation data is sent to a cloud LLM.
- Web search, stock prices, and MCP tools make network requests only when the model calls them.
- `memory.db` contains personal facts about the user. `chatbot.db` contains full chat history. Both are excluded from version control.
- Never commit `.env`. Use your own API keys.

---

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| New chat forgets the user | `USER_ID` differs between chats, or Streamlit was not restarted after code changes |
| Nothing is saved to memory | Check the terminal for `[memory] extraction attempt failed`; a 7B model may struggle with structured output, so try a larger model |
| Memory exists but the reply ignores it | Make the memory instruction in `MEMORY_SYSTEM_ADDON` more direct |
| `ImportError` on startup | The frontend imports `langgraph_backend`; keep the file names unchanged |
| App hangs at startup | MCP OAuth is waiting for login; set `ENABLE_MCP=0` to skip it |
| `database is locked` | Keep `chatbot.db` and `memory.db` as separate files (the default) |
| Slow responses | Memory extraction adds one extra LLM call per message; use a smaller or faster model if needed |

Inspect stored memories directly:

```bash
sqlite3 memory.db "select prefix, key, value from store;"
```

---

## Limitations

- PDF indexes are kept **in memory** and are lost on restart; re-upload the file to chat about it again.
- Memory retrieval loads up to 100 facts as plain text; there is no semantic search yet.
- Memory quality depends on the local model's structured-output reliability.
- The app uses a single fixed `USER_ID`; there is no authentication.

---

## Roadmap

- [ ] Persist FAISS indexes to disk
- [ ] Semantic memory search with embeddings
- [ ] Per-user login and multi-user memory
- [ ] Background memory writing to reduce latency
- [ ] Configurable model selection from the UI
- [ ] Docker setup

---

## Author

**Sadaf Mukhtar**, [@Sadaf244](https://github.com/Sadaf244)
