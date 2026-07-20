def get_retriever(vectorstore, k: int = 4):
    """Return a retriever object from the vector store, top-k chunks."""
    return vectorstore.as_retriever(search_kwargs={"k": k})


def retrieve_chunks(retriever, query: str):
    """
    Run retrieval for a given query.
    Returns (chunk_texts, chunk_metadata) as parallel lists.
    """
    docs = retriever.invoke(query)
    texts = [doc.page_content for doc in docs]
    metadata = [
        {
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page", None),
        }
        for doc in docs
    ]
    return texts, metadata
