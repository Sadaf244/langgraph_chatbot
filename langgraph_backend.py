"""
Backend for the Streamlit chatbot. Fully local: Ollama for chat + embeddings.
Now with LONG-TERM MEMORY (per user, shared across all chat threads).

Setup (once):
    ollama pull qwen2.5:7b
    ollama pull nomic-embed-text
    python -m pip install -U langchain-ollama langchain-community langchain-text-splitters \
        langgraph langgraph-checkpoint-sqlite aiosqlite faiss-cpu pypdf \
        duckduckgo-search python-dotenv requests streamlit fastmcp

Optional .env:
    ALPHAVANTAGE_API_KEY=...   # for get_stock_price
    ENABLE_MCP=0               # set to 0 to skip the MCP expense tracker
    OLLAMA_URL=http://localhost:11434

"""

# NOTE: no `from __future__ import annotations` on purpose. It can stop
# LangChain from recognising the injected `config: RunnableConfig`.

import asyncio
import os
import tempfile
import threading
import uuid
from typing import Annotated, Any, Dict, List, Optional, TypedDict

import aiosqlite
import requests
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langchain_community.vectorstores import FAISS
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool, tool
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.store.base import BaseStore
from langgraph.store.sqlite.aio import AsyncSqliteStore
from pydantic import BaseModel, Field

load_dotenv()

# -------------------
# 0. Dedicated async loop (everything async runs on this one loop)
# -------------------
_ASYNC_LOOP = asyncio.new_event_loop()
_ASYNC_THREAD = threading.Thread(target=_ASYNC_LOOP.run_forever, daemon=True)
_ASYNC_THREAD.start()


def _submit_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, _ASYNC_LOOP)


def run_async(coro, timeout: Optional[float] = None):
    return _submit_async(coro).result(timeout=timeout)


def submit_async_task(coro):
    """Schedule a coroutine on the backend event loop."""
    return _submit_async(coro)


# -------------------
# 1. LLM + embeddings (Ollama only)
# -------------------
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

llm = ChatOllama(model="qwen2.5:7b", base_url=OLLAMA_URL, temperature=0)
embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url=OLLAMA_URL)

# -------------------
# 2. PDF retrievers (per thread, in memory)
# -------------------
_THREAD_RETRIEVERS: Dict[str, Any] = {}
_THREAD_METADATA: Dict[str, dict] = {}


def _get_retriever(thread_id: Optional[str]):
    if thread_id and str(thread_id) in _THREAD_RETRIEVERS:
        return _THREAD_RETRIEVERS[str(thread_id)]
    return None


def ingest_pdf(file_bytes: bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    """Build a FAISS retriever for the uploaded PDF and store it for the thread."""
    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        docs = PyPDFLoader(temp_path).load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(docs)

        vector_store = FAISS.from_documents(chunks, embeddings)
        retriever = vector_store.as_retriever(
            search_type="similarity", search_kwargs={"k": 4}
        )

        summary = {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }
        _THREAD_RETRIEVERS[str(thread_id)] = retriever
        _THREAD_METADATA[str(thread_id)] = summary
        return summary
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass


# -------------------
# 3. Built-in tools
# -------------------
search_tool = DuckDuckGoSearchRun(
    api_wrapper=DuckDuckGoSearchAPIWrapper(region="us-en")
)


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div, mod
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        elif operation == "mod":
            if second_num == 0:
                return {"error": "Modulo by zero is not allowed"}
            result = first_num % second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}

        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result,
        }
    except Exception as e:
        return {"error": str(e)}


@tool
def get_stock_price(symbol: str) -> dict:
    """Fetch the latest stock price for a symbol (e.g. 'AAPL', 'TSLA') from Alpha Vantage."""
    api_key = os.getenv("ALPHAVANTAGE_API_KEY")
    if not api_key:
        return {"error": "ALPHAVANTAGE_API_KEY is not set in .env"}
    r = requests.get(
        "https://www.alphavantage.co/query",
        params={"function": "GLOBAL_QUOTE", "symbol": symbol, "apikey": api_key},
        timeout=20,
    )
    return r.json()


@tool
def rag_tool(query: str, config: RunnableConfig) -> dict:
    """Retrieve relevant information from the PDF uploaded to this chat."""
    # thread_id comes from the runtime config, so the model never has to pass it
    thread_id = (config or {}).get("configurable", {}).get("thread_id")
    retriever = _get_retriever(thread_id)
    if retriever is None:
        return {
            "error": "No document indexed for this chat. Upload a PDF first.",
            "query": query,
        }

    result = retriever.invoke(query)
    return {
        "query": query,
        "context": [doc.page_content for doc in result],
        "metadata": [doc.metadata for doc in result],
        "source_file": _THREAD_METADATA.get(str(thread_id), {}).get("filename"),
    }


# -------------------
# 4. MCP tools (optional)
#    Uses fastmcp's Client directly, so there is no langchain-mcp-adapters
#    version to clash with. The first run opens a browser for OAuth login.
# -------------------
MCP_URL = "https://dangerous-emerald-grouse.fastmcp.app/mcp"
_MCP_CLIENT = None  # kept open for the life of the process


def _wrap_mcp_tool(client, mcp_tool) -> StructuredTool:
    name = mcp_tool.name

    async def _call(**kwargs):
        result = await client.call_tool(name, kwargs)
        text = "\n".join(
            getattr(block, "text", str(block)) for block in (result.content or [])
        )
        return text or str(getattr(result, "data", ""))

    return StructuredTool.from_function(
        coroutine=_call,
        name=name,
        description=mcp_tool.description or name,
        args_schema=mcp_tool.inputSchema,  # JSON schema dict
    )


async def _load_mcp_tools():
    global _MCP_CLIENT
    from fastmcp import Client  # imported here so a bad install can't break startup

    client = Client(MCP_URL, auth="oauth")
    await client.__aenter__()
    _MCP_CLIENT = client
    return [_wrap_mcp_tool(client, t) for t in await client.list_tools()]


def load_mcp_tools():
    if os.getenv("ENABLE_MCP", "1") == "0":
        return []
    try:
        return run_async(_load_mcp_tools(), timeout=120)
    except Exception as e:
        print(f"[warn] Could not load MCP tools: {e!r}")
        return []


mcp_tools = load_mcp_tools()

tools = [search_tool, get_stock_price, calculator, rag_tool, *mcp_tools]
llm_with_tools = llm.bind_tools(tools)

print("Available tools:", [t.name for t in tools])


# -------------------
# 5. Long-term memory store (SQLite, persistent, local)
#    Separate DB file from the checkpointer to avoid write-lock contention.
# -------------------
MEMORY_DB = "memory.db"
DEFAULT_USER_ID = "default_user"
MAX_MEMORIES = 100  # store.search() returns only 10 by default, so always pass a limit


async def _init_store() -> AsyncSqliteStore:
    conn = await aiosqlite.connect(MEMORY_DB, isolation_level=None)
    store = AsyncSqliteStore(conn)
    await store.setup()  # idempotent: creates tables if missing
    return store


store: AsyncSqliteStore = run_async(_init_store())


def _user_id(config: Optional[RunnableConfig]) -> str:
    uid = (config or {}).get("configurable", {}).get("user_id")
    return str(uid) if uid else DEFAULT_USER_ID


def _memory_ns(user_id: str) -> tuple:
    return ("user", user_id, "details")


# -------------------
# 6. Memory extraction (small structured-output LLM call)
# -------------------
class MemoryItem(BaseModel):
    text: str = Field(description="Atomic user memory, one short sentence")
    is_new: bool = Field(description="True if new, false if duplicate")


class MemoryDecision(BaseModel):
    should_write: bool
    memories: List[MemoryItem] = Field(default_factory=list)


MEMORY_PROMPT = """You are responsible for updating and maintaining accurate user memory.

CURRENT USER DETAILS (existing memories):
{user_details_content}

TASK:
- Review the user's latest message.
- Extract user-specific info worth storing long-term (identity, stable preferences, ongoing projects/goals).
- Do NOT store questions, one-off requests, or anything about the current task only.
- For each extracted item, set is_new=true ONLY if it adds NEW information compared to CURRENT USER DETAILS.
- If it is basically the same meaning as something already present, set is_new=false.
- Keep each memory as a short atomic sentence.
- No speculation; only facts stated by the user.
- If there is nothing memory-worthy, return should_write=false and an empty list.
"""

# Separate model instance (no tools bound). The "nostream" tag keeps its output
# out of the token stream your Streamlit UI reads with stream_mode="messages".
memory_llm = ChatOllama(model="qwen2.5:7b", base_url=OLLAMA_URL, temperature=0)
memory_extractor = memory_llm.with_structured_output(MemoryDecision).with_config(
    tags=["nostream"]
)


# Fallback if the default structured-output mode fails on a small local model
memory_extractor_fc = memory_llm.with_structured_output(
    MemoryDecision, method="function_calling"
).with_config(tags=["nostream"])

MEMORY_DEBUG = os.getenv("MEMORY_DEBUG", "1") == "1"


def _dbg(*args):
    if MEMORY_DEBUG:
        print("[memory]", *args)


def _norm(s: str) -> str:
    return " ".join(s.lower().split()).rstrip(".")


async def _read_memories(user_id: str) -> List[str]:
    items = await store.asearch(_memory_ns(user_id), limit=MAX_MEMORIES)
    return [it.value.get("data", "") for it in items if it.value.get("data")]


# -------------------
# 7. State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# -------------------
# 8. Nodes
# -------------------
SYSTEM_PROMPT = (
    "You are a helpful assistant. For questions about the uploaded PDF, call the "
    "`rag_tool` with just the search query. You can also use web search, the stock "
    "price tool, the calculator, and any expense tools when helpful. If rag_tool "
    "says no document is indexed, ask the user to upload a PDF."
)

MEMORY_SYSTEM_ADDON = """

USER MEMORY (facts the user told you in earlier conversations; may be empty):
{user_details_content}

If memory is available, personalize your replies with it: address the user by name when
natural, and reference their known projects, tools, and preferences. Use only what is
listed above; never assume or invent personal details. Do not mention that you have a
"memory" unless the user asks."""


async def remember_node(state: ChatState, config: RunnableConfig, *, store: BaseStore):
    """Runs before every user turn: extract new facts and persist them."""
    last = state["messages"][-1]
    if not isinstance(last, HumanMessage) or not isinstance(last.content, str):
        return {}
    if not last.content.strip():
        return {}

    user_id = _user_id(config)
    ns = _memory_ns(user_id)

    existing_list = await _read_memories(user_id)
    existing = "\n".join(existing_list) if existing_list else "(empty)"

    msgs = [
        SystemMessage(content=MEMORY_PROMPT.format(user_details_content=existing)),
        {"role": "user", "content": last.content},
    ]
    decision = None
    for extractor in (memory_extractor, memory_extractor_fc):
        try:
            decision = await extractor.ainvoke(msgs)
            if decision is not None:
                break
        except Exception as e:
            _dbg("extraction attempt failed:", repr(e))
    _dbg(f"user_id={user_id!r} decision={decision}")
    if decision is None:
        return {}  # never let memory break the chat

    if not decision.should_write:
        return {}

    known = {_norm(m) for m in existing_list}
    for mem in decision.memories:
        text = mem.text.strip()
        if mem.is_new and text and _norm(text) not in known:  # code-level dedupe too
            await store.aput(ns, str(uuid.uuid4()), {"data": text})
            _dbg("saved:", text)
            known.add(_norm(text))

    return {}


async def chat_node(state: ChatState, config: RunnableConfig, *, store: BaseStore):
    """LLM node that may answer or request a tool call."""
    memories = await _read_memories(_user_id(config))
    system_text = (
        MEMORY_SYSTEM_ADDON.format(
            user_details_content="\n".join(f"- {m}" for m in memories) or "(empty)"
        ).strip()
        + "\n\n"
        + SYSTEM_PROMPT
    )
    _dbg(f"user_id={_user_id(config)!r} memories_in_prompt={memories}")
    messages = [SystemMessage(content=system_text), *state["messages"]]
    response = await llm_with_tools.ainvoke(messages, config)
    return {"messages": [response]}


tool_node = ToolNode(tools)


# -------------------
# 9. Checkpointer
# -------------------
async def _init_checkpointer():
    conn = await aiosqlite.connect(database="chatbot.db")
    return AsyncSqliteSaver(conn)


checkpointer = run_async(_init_checkpointer())

# -------------------
# 10. Graph:  START -> remember -> chat_node <-> tools
# -------------------
graph = StateGraph(ChatState)
graph.add_node("remember", remember_node)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "remember")
graph.add_edge("remember", "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer, store=store)


# -------------------
# 11. Memory helpers for the UI (sidebar "What I remember", delete, clear)
# -------------------
async def _alist_memories(user_id: str) -> List[dict]:
    items = await store.asearch(_memory_ns(user_id), limit=MAX_MEMORIES)
    return [{"key": it.key, "text": it.value.get("data", "")} for it in items]


def get_user_memories(user_id: str = DEFAULT_USER_ID) -> List[dict]:
    try:
        return run_async(_alist_memories(user_id))
    except Exception as e:
        print(f"Could not load memories: {e}")
        return []


def delete_user_memory(key: str, user_id: str = DEFAULT_USER_ID):
    run_async(store.adelete(_memory_ns(user_id), key))


def clear_user_memories(user_id: str = DEFAULT_USER_ID):
    async def _clear():
        for m in await _alist_memories(user_id):
            await store.adelete(_memory_ns(user_id), m["key"])

    run_async(_clear())


# -------------------
# 12. Helpers (threads, titles)
# -------------------
async def _alist_threads():
    all_threads = set()
    async for checkpoint in checkpointer.alist(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)


def retrieve_all_threads():
    return run_async(_alist_threads())


async def _init_titles_table():
    conn = await aiosqlite.connect(database="chatbot.db")
    await conn.execute(
        "CREATE TABLE IF NOT EXISTS chat_titles ("
        "thread_id TEXT PRIMARY KEY, title TEXT NOT NULL)"
    )
    await conn.commit()
    return conn


_titles_conn = run_async(_init_titles_table())


def thread_has_document(thread_id: str) -> bool:
    return str(thread_id) in _THREAD_RETRIEVERS


def thread_document_metadata(thread_id: str) -> dict:
    return _THREAD_METADATA.get(str(thread_id), {})


async def _asave_title(thread_id: str, title: str):
    await _titles_conn.execute(
        "INSERT INTO chat_titles (thread_id, title) VALUES (?, ?) "
        "ON CONFLICT(thread_id) DO UPDATE SET title = excluded.title",
        (str(thread_id), title),
    )
    await _titles_conn.commit()


async def _aload_titles() -> dict:
    async with _titles_conn.execute("SELECT thread_id, title FROM chat_titles") as cur:
        rows = await cur.fetchall()
    return {tid: title for tid, title in rows}


def save_chat_title(thread_id: str, title: str):
    try:
        run_async(_asave_title(thread_id, title))
    except Exception as e:
        print(f"Could not save title: {e}")


def load_chat_titles() -> dict:
    try:
        return run_async(_aload_titles())
    except Exception as e:
        print(f"Could not load titles: {e}")
        return {}


async def _agenerate_chat_title(user_input: str) -> str:
    prompt = (
        "Generate a short chat title (maximum 4 words) "
        "for this message. Reply with only the title.\n\n" + user_input
    )
    response = await llm.ainvoke(prompt)
    return response.content.strip()[:40] or "New Chat"


def generate_chat_title(user_input: str) -> str:
    try:
        return run_async(_agenerate_chat_title(user_input))
    except Exception as e:
        print(f"Title generation error: {e}")
        return user_input[:30] or "New Chat"