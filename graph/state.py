from typing import Annotated, TypedDict, List
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Shared state passed between all nodes in the graph."""
    messages: Annotated[List[BaseMessage], add_messages]
    question: str
    retriever: object              
    retrieved_chunks: List[str]    
    retrieved_metadata: List[dict]   
    retrieval_ok: bool              
    retry_count: int               
    final_answer: str
    sources: List[dict]           
