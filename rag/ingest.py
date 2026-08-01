
import os
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat
from docling.chunking import HybridChunker
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
 
# Loaded once and reused — downloads models the first time they're called.
_embeddings = None
_converter = None
 
 
def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return _embeddings
 
 
def get_converter():
    global _converter
    if _converter is None:
        # Force OCR on: without this, Docling only pulls text from a real
        # text layer. Scanned/screenshotted PDFs (image-only pages, no text
        # objects) silently return almost nothing, which then makes every
        # question look like "insufficient information" downstream.
        pipeline_options = PdfPipelineOptions(do_ocr=True, do_table_structure=True)
        _converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
        )
    return _converter
 
 
def load_and_chunk_with_docling(file_path: str, max_tokens: int = 512):
    """
    Parse the PDF with Docling — this understands document layout, so tables,
    headers, and lists are recognized as structured elements rather than
    flattened into raw text. Then chunk with Docling's HybridChunker, which
    respects that structure (keeps a table's rows/cells together, attaches
    the nearest heading as context) instead of blindly splitting every
    N characters the way RecursiveCharacterTextSplitter does.
    """
    converter = get_converter()
    result = converter.convert(file_path)
    docling_doc = result.document
 
    chunker = HybridChunker(max_tokens=max_tokens)
    chunk_iter = chunker.chunk(docling_doc)
 
    documents = []
    for i, chunk in enumerate(chunk_iter):
        # contextualize() prepends heading/section context to the chunk text,
        # so a table chunk still "knows" which section it belongs to.
        text = chunker.contextualize(chunk)
 
        page_no = None
        try:
            if chunk.meta.doc_items and chunk.meta.doc_items[0].prov:
                page_no = chunk.meta.doc_items[0].prov[0].page_no
        except (AttributeError, IndexError):
            page_no = None
 
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": os.path.basename(file_path),
                    "page": page_no,
                    "chunk_index": i,
                },
            )
        )
    return documents
 
 
def build_vectorstore(chunks, persist_dir: str = "./vector_store"):
    """Embed chunks with a local sentence-transformer model and build a FAISS index."""
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
 
    os.makedirs(persist_dir, exist_ok=True)
    vectorstore.save_local(persist_dir)
    return vectorstore
 
 
def load_vectorstore(persist_dir: str = "./vector_store"):
    """Reload a previously saved FAISS index from disk."""
    embeddings = get_embeddings()
    return FAISS.load_local(persist_dir, embeddings, allow_dangerous_deserialization=True)
 
 
def ingest_pdf(file_path: str, persist_dir: str = "./vector_store"):
    """Convenience wrapper: parse+chunk with Docling -> embed -> build vectorstore."""
    chunks = load_and_chunk_with_docling(file_path)
    return build_vectorstore(chunks, persist_dir=persist_dir)
