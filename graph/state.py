from typing import Annotated, TypedDict, List
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Shared state passed between all nodes in the graph."""
    messages: Annotated[List[BaseMessage], add_messages]
    question: str
    retrieved_chunks: List[str]      # raw chunk texts from retriever
    retrieved_metadata: List[dict]   # metadata (page, source) per chunk
    retrieval_ok: bool               # reflection agent's verdict
    retry_count: int                 # guards against infinite retry loops
    final_answer: str
    sources: List[dict]              # e.g. [{"page": 3, "source": "file.pdf"}]
