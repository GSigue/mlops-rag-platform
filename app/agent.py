r"""LangGraph agentic RAG with eval loops.

Graph (from the original build, Colab deps stripped):

    expand_query -> retrieve_context -> craft_response
      -> score_groundedness --(< threshold & iters left)--> refine_response --|
                            \--(ok)--> check_precision
      check_precision --(< threshold & iters left)--> refine_query --> retrieve_context
                      \--(ok)--> END

Loop protection: MAX_ITERATIONS caps both refine loops.
Secrets come from env (OPENAI_API_KEY). No google.colab, no !pip, no %%writefile.
"""
from __future__ import annotations

import logging
import re
from typing import List, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from app.config import config
from app.retrieval import retrieve, store_is_populated

log = logging.getLogger("agent")


class AgentState(TypedDict):
    query: str            # current (possibly refined) query
    original_query: str   # user's original question
    context: List[Document]
    response: str
    groundedness: float
    precision: float
    iterations: int
    store_empty: bool


def _llm(temperature: float = 0.0) -> ChatOpenAI:
    return ChatOpenAI(model=config.llm_model, temperature=temperature)


def _score(text: str, default: float = 0.0) -> float:
    m = re.search(r"(\d*\.?\d+)", text)
    if not m:
        return default
    try:
        val = float(m.group(1))
    except ValueError:
        return default
    return val / 100.0 if val > 1.0 else val


# --- nodes ---

def expand_query(state: AgentState) -> AgentState:
    if state["iterations"] > 0:
        return state  # already expanded; refinement handles rewriting
    prompt = (
        "Rewrite the user's nutrition question to be more explicit and "
        "retrieval-friendly. Return only the rewritten query.\n\n"
        f"Question: {state['original_query']}"
    )
    expanded = _llm(0.0).invoke([HumanMessage(content=prompt)]).content.strip()
    state["query"] = expanded or state["original_query"]
    return state


def retrieve_context(state: AgentState) -> AgentState:
    if not store_is_populated():
        state["store_empty"] = True
        state["context"] = []
        return state
    state["context"] = retrieve(state["query"])
    return state


def craft_response(state: AgentState) -> AgentState:
    if state.get("store_empty"):
        state["response"] = (
            "The knowledge base has not been ingested yet. Run "
            "`python -m app.retrieval.ingest` with source PDFs in PDF_SOURCE_DIR."
        )
        state["groundedness"] = 1.0
        state["precision"] = 1.0
        return state
    ctx = "\n\n".join(d.page_content for d in state["context"])
    msgs = [
        SystemMessage(content=(
            "You are a nutrition assistant. Answer ONLY from the provided context. "
            "If the context is insufficient, say so explicitly."
        )),
        HumanMessage(content=f"Context:\n{ctx}\n\nQuestion: {state['original_query']}"),
    ]
    state["response"] = _llm(0.2).invoke(msgs).content.strip()
    return state


def score_groundedness(state: AgentState) -> AgentState:
    if state.get("store_empty"):
        return state
    ctx = "\n\n".join(d.page_content for d in state["context"])
    prompt = (
        "Rate from 0 to 1 how fully the ANSWER is supported by the CONTEXT "
        "(1 = every claim grounded, 0 = unsupported). Return only the number.\n\n"
        f"CONTEXT:\n{ctx}\n\nANSWER:\n{state['response']}"
    )
    state["groundedness"] = _score(_llm(0.0).invoke([HumanMessage(content=prompt)]).content)
    return state


def refine_response(state: AgentState) -> AgentState:
    state["iterations"] += 1
    ctx = "\n\n".join(d.page_content for d in state["context"])
    prompt = (
        "Your previous answer was insufficiently grounded. Rewrite it so EVERY "
        "claim is directly supported by the context. Drop unsupported claims.\n\n"
        f"CONTEXT:\n{ctx}\n\nPREVIOUS ANSWER:\n{state['response']}\n\n"
        f"QUESTION: {state['original_query']}"
    )
    state["response"] = _llm(0.0).invoke([HumanMessage(content=prompt)]).content.strip()
    return state


def check_precision(state: AgentState) -> AgentState:
    if state.get("store_empty"):
        return state
    prompt = (
        "Rate from 0 to 1 how directly the ANSWER addresses the QUESTION "
        "(1 = fully on-target, 0 = off-topic). Return only the number.\n\n"
        f"QUESTION: {state['original_query']}\n\nANSWER:\n{state['response']}"
    )
    state["precision"] = _score(_llm(0.0).invoke([HumanMessage(content=prompt)]).content)
    return state


def refine_query(state: AgentState) -> AgentState:
    state["iterations"] += 1
    prompt = (
        "The retrieved context did not let us answer precisely. Rewrite the search "
        "query to retrieve more relevant nutrition information. Return only the query.\n\n"
        f"Original question: {state['original_query']}\n"
        f"Current query: {state['query']}"
    )
    state["query"] = _llm(0.0).invoke([HumanMessage(content=prompt)]).content.strip()
    return state


# --- conditional edges ---

def after_groundedness(state: AgentState) -> str:
    if state.get("store_empty"):
        return "check_precision"
    if state["groundedness"] >= config.groundedness_threshold:
        return "check_precision"
    if state["iterations"] >= config.max_iterations:
        return "check_precision"
    return "refine_response"


def after_precision(state: AgentState) -> str:
    if state.get("store_empty"):
        return END
    if state["precision"] >= config.precision_threshold:
        return END
    if state["iterations"] >= config.max_iterations:
        return END
    return "refine_query"


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("expand_query", expand_query)
    g.add_node("retrieve_context", retrieve_context)
    g.add_node("craft_response", craft_response)
    g.add_node("score_groundedness", score_groundedness)
    g.add_node("refine_response", refine_response)
    g.add_node("check_precision", check_precision)
    g.add_node("refine_query", refine_query)

    g.set_entry_point("expand_query")
    g.add_edge("expand_query", "retrieve_context")
    g.add_edge("retrieve_context", "craft_response")
    g.add_edge("craft_response", "score_groundedness")
    g.add_conditional_edges("score_groundedness", after_groundedness, {
        "refine_response": "refine_response",
        "check_precision": "check_precision",
    })
    g.add_edge("refine_response", "score_groundedness")
    g.add_conditional_edges("check_precision", after_precision, {
        "refine_query": "refine_query",
        END: END,
    })
    g.add_edge("refine_query", "retrieve_context")
    return g.compile()


_GRAPH = None


def get_graph():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()
    return _GRAPH


def answer(query: str) -> dict:
    state: AgentState = {
        "query": query,
        "original_query": query,
        "context": [],
        "response": "",
        "groundedness": 0.0,
        "precision": 0.0,
        "iterations": 0,
        "store_empty": False,
    }
    result = get_graph().invoke(state)
    return {
        "answer": result["response"],
        "groundedness": round(result["groundedness"], 3),
        "precision": round(result["precision"], 3),
        "iterations": result["iterations"],
        "sources": [d.metadata.get("source", "unknown") for d in result["context"]],
        "store_empty": result["store_empty"],
    }
