import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from langgraph_backend import (
    chatbot,
    clear_user_memories,
    delete_user_memory,
    generate_chat_title,
    get_user_memories,
    ingest_pdf,
    load_chat_titles,
    retrieve_all_threads,
    run_async,
    save_chat_title,
    thread_document_metadata,
    thread_has_document,
)
#New One
# Same id for every chat => memory is shared across all conversations.
# (Replace with a real login/user id if you ever have multiple users.)
USER_ID = "u1"

# **************************************** utility functions *************************


def generate_thread_id():
    return str(uuid.uuid4())  # string, to match what the checkpointer stores


def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)
    if thread_id not in st.session_state['chat_titles']:
        st.session_state['chat_titles'][thread_id] = "New Chat"


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(thread_id)
    st.session_state['message_history'] = []


def load_conversation(thread_id):
    state = run_async(
        chatbot.aget_state(
            config={'configurable': {'thread_id': thread_id, 'user_id': USER_ID}}
        )
    )
    return state.values.get('messages', [])


# **************************************** Session Setup ******************************
st.session_state.setdefault('message_history', [])
st.session_state.setdefault('thread_id', generate_thread_id())
st.session_state.setdefault('ingested', {})  # thread_id -> filename

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()

if 'chat_titles' not in st.session_state:
    st.session_state['chat_titles'] = load_chat_titles()

for _t in st.session_state['chat_threads']:
    st.session_state['chat_titles'].setdefault(_t, "New Chat")

add_thread(st.session_state['thread_id'])


# **************************************** Sidebar UI *********************************
st.sidebar.title('LangGraph Chatbot')

if st.sidebar.button('New Chat'):
    reset_chat()

# --- Long-term memory panel (read fresh from the DB on every rerun)
with st.sidebar.expander("🧠 What I remember", expanded=False):
    memories = get_user_memories(USER_ID)
    if not memories:
        st.caption("Nothing stored yet.")
    for m in memories:
        col_text, col_btn = st.columns([5, 1])
        col_text.write(f"• {m['text']}")
        if col_btn.button("✕", key=f"del_mem_{m['key']}", help="Forget this"):
            delete_user_memory(m['key'], USER_ID)
            st.rerun()
    if memories and st.button("Clear all memory", key="clear_mem"):
        clear_user_memories(USER_ID)
        st.rerun()

# --- PDF upload (one uploader per thread, so a file never leaks into another chat)
st.sidebar.divider()
active_thread = st.session_state['thread_id']

uploaded_pdf = st.sidebar.file_uploader(
    "Upload a PDF", type=["pdf"], key=f"pdf_{active_thread}"
)

if uploaded_pdf is not None:
    if st.session_state['ingested'].get(active_thread) != uploaded_pdf.name:
        try:
            with st.sidebar.status("Indexing PDF...", expanded=False):
                summary = ingest_pdf(
                    uploaded_pdf.getvalue(), active_thread, uploaded_pdf.name
                )
            st.session_state['ingested'][active_thread] = uploaded_pdf.name
            st.sidebar.success(f"{summary['filename']}: {summary['chunks']} chunks")
        except Exception as e:
            st.sidebar.error(f"Could not index PDF: {e}")

if thread_has_document(active_thread):
    meta = thread_document_metadata(active_thread)
    st.sidebar.caption(f"📄 {meta.get('filename')}")

# --- Conversation list
st.sidebar.header('My Conversations')

for thread_id in st.session_state['chat_threads'][::-1]:
    chat_title = st.session_state['chat_titles'].get(thread_id, "New Chat")
    if st.sidebar.button(chat_title, key=f"chat_{thread_id}"):
        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []
        for msg in messages:
            # skip tool outputs and empty tool-call turns
            if isinstance(msg, HumanMessage):
                temp_messages.append({'role': 'user', 'content': msg.content})
            elif isinstance(msg, AIMessage) and msg.content:
                temp_messages.append({'role': 'assistant', 'content': msg.content})

        st.session_state['message_history'] = temp_messages
        st.rerun()

# --- Rename
with st.sidebar.expander("Rename Chat"):
    current_thread = st.session_state['thread_id']

    new_title = st.text_input(
        "Enter new chat name",
        value=st.session_state['chat_titles'][current_thread],
        key=f"rename_{current_thread}",
    )

    if st.button("Save Name"):
        if new_title.strip():
            st.session_state['chat_titles'][current_thread] = new_title.strip()
            save_chat_title(current_thread, new_title.strip())
            st.success("Chat renamed!")
            st.rerun()


# **************************************** Main UI ************************************
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.markdown(message['content'])

user_input = st.chat_input('Type here')

if user_input:
    current_thread = st.session_state['thread_id']

    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.markdown(user_input)

    CONFIG = {
        # user_id is what the memory node/store use; thread_id is per-chat history
        "configurable": {"thread_id": current_thread, "user_id": USER_ID},
        "metadata": {"thread_id": current_thread, "user_id": USER_ID},
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant"):
        status_holder = {"box": None}

        def ai_only_stream():
            agen = chatbot.astream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ).__aiter__()

            while True:
                try:
                    message_chunk, metadata = run_async(agen.__anext__())
                except StopAsyncIteration:
                    break

                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    label = f"🔧 Using `{tool_name}` …"
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(label, expanded=True)
                    else:
                        status_holder["box"].update(
                            label=label, state="running", expanded=True
                        )

                # Only stream the chat model's text (ignore anything from the memory node)
                if (
                    isinstance(message_chunk, AIMessage)
                    and message_chunk.content
                    and metadata.get("langgraph_node") == "chat_node"
                ):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="✅ Tool finished", state="complete", expanded=False
            )

    st.session_state['message_history'].append(
        {'role': 'assistant', 'content': ai_message}
    )

    # Generate a title only for the first message
    if st.session_state['chat_titles'][current_thread] == "New Chat":
        new_auto_title = generate_chat_title(user_input)
        st.session_state['chat_titles'][current_thread] = new_auto_title
        save_chat_title(current_thread, new_auto_title)

    st.rerun()