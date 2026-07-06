# streamlit_app.py
import streamlit as st
import asyncio
import os
import json
import uuid
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from sentence_transformers import SentenceTransformer
from functools import partial
from dotenv import load_dotenv
from pydantic_ai import Agent, RunContext
from dataclasses import dataclass
from typing import List
from litellm import completion
from colorama import Fore

load_dotenv()

# ═══════════════════════════════════════════════════════════
# SHARED SETUP — used by both RAG agent and episodic memory
# ═══════════════════════════════════════════════════════════

llm        = os.getenv("LLM", "huggingface/meta-llama/Llama-3.1-8B-Instruct")
api_key    = os.getenv("HUGGINGFACE_API_KEY")
emb_model  = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# ── RAG ChromaDB (pydantic docs) ──────────────────────────
rag_chroma_client = chromadb.PersistentClient(path="./crawl_rag_agent_1")
st_ef = SentenceTransformerEmbeddingFunction(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
rag_collection = rag_chroma_client.get_or_create_collection(
    name="pydantic_docs",
    metadata={"hnsw:space": "cosine"},
    embedding_function=st_ef
)

# ── Episodic Memory ChromaDB ──────────────────────────────
mem_chroma_client = chromadb.PersistentClient(path="./memory_chroma_db")
memory_collection = mem_chroma_client.get_or_create_collection(
    name="episodic_memory",
    metadata={"hnsw:space": "cosine"}
)

# ═══════════════════════════════════════════════════════════
# ASYNC HELPERS
# ═══════════════════════════════════════════════════════════

def _sync_get_embedding(text: str) -> List[float]:
    return emb_model.encode(text).astype(float).tolist()

async def get_embedding_async(text: str) -> List[float]:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, partial(_sync_get_embedding, text))

def _sync_completion(messages: list) -> str:
    response = completion(model=llm, api_key=api_key, messages=messages)
    return response.choices[0].message.content

async def async_completion(messages: list) -> str:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, partial(_sync_completion, messages))

# ═══════════════════════════════════════════════════════════
# EPISODIC MEMORY FUNCTIONS
# ═══════════════════════════════════════════════════════════

reflection_prompt_template = """
You are analyzing conversations to create memories for future interactions.
Extract key elements helpful for similar future conversations.

Output valid JSON in exactly this format:
{
    "context_tags": ["tag1", "tag2"],
    "conversation_summary": "one sentence summary",
    "what_worked": "most effective approach",
    "what_to_avoid": "most important pitfall"
}

Do not include any text outside the JSON object.

Here is the conversation:
"""

def format_messages_for_reflection(messages: list) -> str:
    # Skip system messages, only format user/assistant turns
    return "\n".join(
        json.dumps(m) for m in messages
        if m["role"] in ("user", "assistant")
    )

def add_episodic_memory(messages: list):
    """Reflect on conversation and store in episodic memory."""
    try:
        user_msg = format_messages_for_reflection(messages)
        reflection_messages = [
            {"role": "system",  "content": reflection_prompt_template},
            {"role": "user",    "content": user_msg}
        ]

        response = completion(
            model=llm,
            messages=reflection_messages,
            api_key=api_key
        )
        reflection = json.loads(response.choices[0].message.content)

        memory_collection.add(
            ids=[str(uuid.uuid4())],
            documents=[reflection["conversation_summary"]],   # embedded + searched
            metadatas=[{
                "conversation":         user_msg,
                "context_tags":         ",".join(reflection["context_tags"]),
                "conversation_summary": reflection["conversation_summary"],
                "what_worked":          reflection["what_worked"],
                "what_to_avoid":        reflection["what_to_avoid"]
            }]
        )
        return True
    except Exception as e:
        st.error(f"Error storing memory: {e}")
        return False

def episodic_recall(user_query: str, n_results: int = 2):
    """Search episodic memory for relevant past conversations."""
    try:
        result = memory_collection.query(
            query_texts=[user_query],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )

        if not result["ids"][0]:
            return None

        memories = []
        for i in range(len(result["ids"][0])):
            memories.append({
                "conversation_summary": result["metadatas"][0][i]["conversation_summary"],
                "context_tags":         result["metadatas"][0][i]["context_tags"].split(","),
                "what_worked":          result["metadatas"][0][i]["what_worked"],
                "what_to_avoid":        result["metadatas"][0][i]["what_to_avoid"],
                "similarity_score":     round(1 - result["distances"][0][i], 3)
            })
        return memories
    except Exception as e:
        st.error(f"Error recalling memory: {e}")
        return None

# ═══════════════════════════════════════════════════════════
# PYDANTIC AI RAG AGENT
# ═══════════════════════════════════════════════════════════

@dataclass
class PydanticAIDeps:
    chroma_collection: chromadb.Collection

system_prompt = """
You are an expert on Pydantic AI - a Python AI agent framework. You have access to all 
the documentation including examples, API reference, and other resources.

Your only job is to assist with Pydantic AI questions.

Always look at the documentation with provided tools before answering.
Start with RAG (retrieve_relevant_documentation), then check available pages 
(list_documentation_pages), then fetch specific pages (get_page_content) if needed.

Be honest when you can't find something in the docs.
"""

pydantic_ai_expert = Agent(
    llm,
    system_prompt=system_prompt,
    deps_type=PydanticAIDeps,
    retries=2
)

# ── Tool 1 ────────────────────────────────────────────────
@pydantic_ai_expert.tool
async def retrieve_relevant_documentation(ctx: RunContext[PydanticAIDeps], user_query: str) -> str:
    """Retrieve relevant documentation chunks based on the query with RAG."""
    try:
        query_embedding = await get_embedding_async(user_query)

        results = ctx.deps.chroma_collection.query(
            query_embeddings=[query_embedding],         # Bug 2 fixed: list of lists
            n_results=5,
            where={"source": "pydantic_ai_docs"},
            include=["documents", "metadatas"]
        )

        if not results["ids"][0]:
            return "No relevant documentation found."

        formatted_chunks = []
        for i in range(len(results["ids"][0])):
            title   = results["metadatas"][0][i]["title"]
            content = results["documents"][0][i]        # Bug 1 fixed: "documents" not "content"
            formatted_chunks.append(f"# {title}\n\n{content}")

        return "\n\n---\n\n".join(formatted_chunks)

    except Exception as e:
        return f"Error retrieving documentation: {str(e)}"

# ── Tool 2 ────────────────────────────────────────────────
@pydantic_ai_expert.tool
async def list_documentation_pages(ctx: RunContext[PydanticAIDeps]) -> List[str]:
    """Retrieve a list of all available Pydantic AI documentation pages."""
    try:
        result = ctx.deps.chroma_collection.get(
            where={"source": "pydantic_ai_docs"},
            include=["metadatas"]
        )
        if not result["ids"]:
            return []
        return sorted(set(meta["url"] for meta in result["metadatas"]))
    except Exception as e:
        return []

# ── Tool 3 ────────────────────────────────────────────────
@pydantic_ai_expert.tool
async def get_page_content(ctx: RunContext[PydanticAIDeps], url: str) -> str:
    """Retrieve the full content of a specific documentation page."""
    try:
        results = ctx.deps.chroma_collection.get(
            where={
                "$and": [
                    {"url":    {"$eq": url}},
                    {"source": {"$eq": "pydantic_ai_docs"}}
                ]
            },
            include=["documents", "metadatas"]
        )
        if not results["ids"]:
            return f"No content found for URL: {url}"

        chunks = sorted(
            zip(results["metadatas"], results["documents"]),
            key=lambda x: x[0]["chunk_number"]
        )
        page_title = chunks[0][0]["title"].split(' - ')[0]
        formatted = [f"# {page_title}\n"]
        for _, content in chunks:
            formatted.append(content)
        return "\n\n".join(formatted)
    except Exception as e:
        return f"Error retrieving page content: {str(e)}"

# ═══════════════════════════════════════════════════════════
# CORE AGENT RUNNER
# ═══════════════════════════════════════════════════════════

async def run_agent(user_input: str, memories: list) -> str:
    """
    Run the RAG agent with episodic memory injected into system context.
    Memories are passed as additional context, not as a separate system message.
    """
    deps = PydanticAIDeps(chroma_collection=rag_collection)

    # Build memory context string to inject
    memory_context = ""
    if memories:
        memory_context = "\n\n## Relevant Past Interactions:\n"
        for m in memories:
            memory_context += f"""
- **Summary**: {m['conversation_summary']}
- **What worked**: {m['what_worked']}
- **What to avoid**: {m['what_to_avoid']}
- **Similarity**: {m['similarity_score']}
---"""

    # Inject memory into the user message as additional context
    # This is cleaner than adding a second system message
    augmented_input = user_input
    if memory_context:
        augmented_input = f"{user_input}\n\n{memory_context}"

    result = await pydantic_ai_expert.run(augmented_input, deps=deps)
    return result.data

# ═══════════════════════════════════════════════════════════
# STREAMLIT UI
# ═══════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Pydantic AI Expert",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Pydantic AI Expert")
st.caption("RAG-powered assistant with episodic memory")

# ── Sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    n_memory_results = st.slider("Memory results to recall", 1, 5, 2)
    show_memory      = st.toggle("Show recalled memories", value=True)
    show_tool_calls  = st.toggle("Show agent thinking", value=False)

    st.divider()
    st.header("💾 Session Memory")

    # Save memory button
    if st.button("💾 Save This Session to Memory", use_container_width=True):
        if len(st.session_state.get("messages", [])) > 1:
            with st.spinner("Reflecting on conversation..."):
                success = add_episodic_memory(st.session_state.messages)
            if success:
                st.success("Session saved to episodic memory!")
            else:
                st.error("Failed to save memory.")
        else:
            st.info("No conversation to save yet.")

    st.divider()

    # Show all stored memories
    st.header("🧠 Stored Memories")
    if st.button("View all memories", use_container_width=True):
        try:
            all_memories = memory_collection.get(include=["metadatas"])
            if all_memories["ids"]:
                for i, meta in enumerate(all_memories["metadatas"]):
                    with st.expander(f"Memory {i+1}: {meta['conversation_summary'][:50]}..."):
                        st.write(f"**Tags:** {meta['context_tags']}")
                        st.write(f"**What worked:** {meta['what_worked']}")
                        st.write(f"**What to avoid:** {meta['what_to_avoid']}")
            else:
                st.info("No memories stored yet.")
        except Exception as e:
            st.error(f"Error loading memories: {e}")

    st.divider()

    # Clear chat
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Initialize session state ──────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Display chat history ──────────────────────────────────
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ── Chat input ────────────────────────────────────────────
if user_input := st.chat_input("Ask about Pydantic AI..."):

    # Show user message
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Step 1: Recall episodic memories
    memories = episodic_recall(user_input, n_results=n_memory_results)

    # Show recalled memories in UI if enabled
    if show_memory and memories:
        with st.expander(f"🧠 {len(memories)} relevant memories recalled", expanded=False):
            for i, m in enumerate(memories):
                st.markdown(f"**Memory {i+1}** (similarity: {m['similarity_score']})")
                st.markdown(f"- **Summary**: {m['conversation_summary']}")
                st.markdown(f"- **What worked**: {m['what_worked']}")
                st.markdown(f"- **Tags**: {', '.join(m['context_tags'])}")
                st.divider()

    # Step 2: Run RAG agent with memory context
    with st.chat_message("assistant"):
        with st.spinner("Searching documentation..."):
            try:
                # Run async agent from sync streamlit context
                response = asyncio.run(run_agent(user_input, memories))
                st.markdown(response)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response
                })
            except Exception as e:
                st.error(f"Error: {e}")