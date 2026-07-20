import os
from langchain_ollama import ChatOllama
from graph.state import AgentState

# Running fully local via Ollama — no API key, no per-token cost.
# Requires Ollama installed and running (https://ollama.com) with the model pulled:
#   ollama pull llama3.1
llm = ChatOllama(model="llama3.1", temperature=0)

# --- To switch back to Claude later, comment the two lines above and use: ---
# from langchain_anthropic import ChatAnthropic
# llm = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)
# (needs ANTHROPIC_API_KEY set in .env and langchain-anthropic installed)

MAX_RETRIES = 2


def retriever_node(state: AgentState) -> dict:
    """
    Thought: what does the question need from the docs?
    Action: call the retriever (injected via app state at call-time, see main.py)
    Observation: store retrieved_chunks + metadata in state
    """
    retriever = state.get("_retriever_ref")  # injected at invoke time
    if retriever is None:
        return {
            "retrieved_chunks": [],
            "retrieved_metadata": [],
        }

    from rag.retriever import retrieve_chunks

    texts, metadata = retrieve_chunks(retriever, state["question"])

    return {
        "retrieved_chunks": texts,
        "retrieved_metadata": metadata,
        "retry_count": state.get("retry_count", 0) + 1,
    }


def reflection_node(state: AgentState) -> dict:
    """
    Critique step: does retrieved_chunks actually answer state['question']?
    Uses the LLM as a judge. Sets retrieval_ok True/False.
    """
    chunks = state.get("retrieved_chunks", [])

    if not chunks:
        return {"retrieval_ok": False}

    context = "\n\n---\n\n".join(chunks)
    critique_prompt = f"""You are judging whether retrieved document excerpts are
sufficient to answer a question. Respond with ONLY "YES" or "NO".

Question: {state['question']}

Retrieved excerpts:
{context}

Do these excerpts contain enough information to answer the question accurately?
Answer with only YES or NO."""

    response = llm.invoke(critique_prompt)
    verdict = response.content.strip().upper()

    return {"retrieval_ok": verdict.startswith("YES")}


def synthesis_node(state: AgentState) -> dict:
    """
    Generate the final answer from retrieved_chunks + question.
    Falls back to an honest "I don't know" if reflection flagged retrieval as insufficient
    and retries have been exhausted.
    """
    chunks = state.get("retrieved_chunks", [])
    metadata = state.get("retrieved_metadata", [])

    if not state.get("retrieval_ok", False):
        return {
            "final_answer": (
                "I couldn't find enough information in the document to answer "
                "this question confidently. Could you rephrase, or is this covered "
                "elsewhere in the document?"
            ),
            "sources": [],
        }

    context = "\n\n---\n\n".join(
        f"[Source {i+1}, page {meta.get('page')}]\n{chunk}"
        for i, (chunk, meta) in enumerate(zip(chunks, metadata))
    )

    prompt = f"""Answer the question using ONLY the context below. Cite sources
inline like [Source 1] where relevant. If the context is insufficient, say so
plainly rather than guessing.

Context:
{context}

Question: {state['question']}

Answer:"""

    response = llm.invoke(prompt)

    return {
        "final_answer": response.content,
        "sources": metadata,
    }
