from langgraph.graph import StateGraph, END
from graph.state import AgentState
from graph.nodes import retriever_node, reflection_node, synthesis_node, MAX_RETRIES


def should_retry_or_answer(state: AgentState) -> str:
    """
    Conditional edge after reflection:
    - If retrieval looked sufficient -> go to synthesis
    - If not, and we haven't hit MAX_RETRIES -> retry retrieval
    - If not, and retries are exhausted -> go to synthesis anyway
      (synthesis_node will produce an honest "I don't know" response)
    """
    if state.get("retrieval_ok"):
        return "synthesis"
    if state.get("retry_count", 0) < MAX_RETRIES:
        return "retriever"
    return "synthesis"


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("retriever", retriever_node)
    graph.add_node("reflection", reflection_node)
    graph.add_node("synthesis", synthesis_node)

    graph.set_entry_point("retriever")
    graph.add_edge("retriever", "reflection")
    graph.add_conditional_edges(
        "reflection",
        should_retry_or_answer,
        {"synthesis": "synthesis", "retriever": "retriever"},
    )
    graph.add_edge("synthesis", END)

    return graph.compile()
