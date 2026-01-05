"""
PDF Processor and Vector Store Builder
Handles PDF parsing, chunking, and FAISS index creation
"""

import os
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.schema import Document

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.config import (
    PDF_PATH, FAISS_INDEX_PATH, RAW_DATA_DIR,
    CHUNK_SIZE, CHUNK_OVERLAP,
    llm_manager
)


@dataclass
class ProcessingResult:
    """Result of PDF processing"""
    num_pages: int
    num_chunks: int
    avg_chunk_size: float
    success: bool
    error: Optional[str] = None


def find_pdf_file(pdf_path: str = PDF_PATH) -> Optional[str]:
    """Find PDF file, trying alternative names if needed."""
    if os.path.exists(pdf_path):
        return pdf_path
    
    # Try alternative names
    alt_names = [
        "fraud_report.pdf",
        "Understanding Credit Card Frauds.pdf",
        "2024 REPORT ON PAYMENT FRAUD.pdf",
        "payment_fraud_report.pdf",
        "credit_card_fraud.pdf"
    ]
    
    pdf_dir = os.path.dirname(pdf_path) or RAW_DATA_DIR
    
    for alt in alt_names:
        alt_path = os.path.join(pdf_dir, alt)
        if os.path.exists(alt_path):
            return alt_path
    
    # Check for any PDF in the directory
    if os.path.exists(pdf_dir):
        for f in os.listdir(pdf_dir):
            if f.lower().endswith('.pdf'):
                return os.path.join(pdf_dir, f)
    
    return None


def load_pdf(pdf_path: str) -> Tuple[List[Document], Optional[str]]:
    """
    Load PDF and return list of documents.
    
    Returns:
        Tuple of (documents, error_message)
    """
    actual_path = find_pdf_file(pdf_path)
    
    if not actual_path:
        return [], f"PDF not found. Please add a PDF to {RAW_DATA_DIR}"
    
    print(f"Loading PDF from: {actual_path}")
    
    try:
        loader = PyPDFLoader(actual_path)
        documents = loader.load()
        print(f"Loaded {len(documents)} pages")
        return documents, None
        
    except Exception as e:
        return [], f"Failed to load PDF: {str(e)}"


def chunk_documents(
    documents: List[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP
) -> List[Document]:
    """Split documents into smaller chunks for embedding."""
    if not documents:
        return []
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    chunks = text_splitter.split_documents(documents)
    
    # Enrich metadata
    for i, chunk in enumerate(chunks):
        chunk.metadata['chunk_index'] = i
        chunk.metadata['chunk_size'] = len(chunk.page_content)
    
    print(f"Created {len(chunks)} chunks from {len(documents)} pages")
    return chunks


def create_vectorstore(
    chunks: List[Document],
    save_path: str = FAISS_INDEX_PATH,
    use_openai_embeddings: bool = False
) -> Tuple[Optional[FAISS], Optional[str]]:
    """
    Create FAISS vector store from document chunks.
    
    Returns:
        Tuple of (vectorstore, error_message)
    """
    if not chunks:
        return None, "No chunks to embed"
    
    print(f"Creating embeddings for {len(chunks)} chunks...")
    
    try:
        # Choose embeddings
        if use_openai_embeddings and llm_manager.openai_embeddings:
            embeddings = llm_manager.openai_embeddings
            print("Using OpenAI embeddings")
        else:
            embeddings = llm_manager.embeddings
            print("Using HuggingFace embeddings (free)")
        
        # Create vector store
        vectorstore = FAISS.from_documents(chunks, embeddings)
        
        # Save to disk
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        vectorstore.save_local(save_path)
        print(f"Vector store saved to: {save_path}")
        
        return vectorstore, None
        
    except Exception as e:
        return None, f"Failed to create vector store: {str(e)}"


def load_vectorstore(load_path: str = FAISS_INDEX_PATH) -> Tuple[Optional[FAISS], Optional[str]]:
    """
    Load existing FAISS vector store.
    
    Returns:
        Tuple of (vectorstore, error_message)
    """
    if not os.path.exists(load_path):
        return None, f"Vector store not found at: {load_path}"
    
    try:
        embeddings = llm_manager.embeddings
        vectorstore = FAISS.load_local(
            load_path,
            embeddings,
            allow_dangerous_deserialization=True
        )
        print(f"Vector store loaded from: {load_path}")
        return vectorstore, None
        
    except Exception as e:
        return None, f"Failed to load vector store: {str(e)}"


def process_pdf_complete(
    pdf_path: str = PDF_PATH,
    vectorstore_path: str = FAISS_INDEX_PATH,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP
) -> ProcessingResult:
    """
    Complete PDF processing pipeline.
    """
    # Load PDF
    documents, error = load_pdf(pdf_path)
    if error:
        return ProcessingResult(
            num_pages=0,
            num_chunks=0,
            avg_chunk_size=0,
            success=False,
            error=error
        )
    
    # Chunk documents
    chunks = chunk_documents(documents, chunk_size, chunk_overlap)
    
    if not chunks:
        return ProcessingResult(
            num_pages=len(documents),
            num_chunks=0,
            avg_chunk_size=0,
            success=False,
            error="No chunks created from PDF"
        )
    
    # Create vector store
    vectorstore, error = create_vectorstore(chunks, vectorstore_path)
    
    if error:
        return ProcessingResult(
            num_pages=len(documents),
            num_chunks=len(chunks),
            avg_chunk_size=sum(len(c.page_content) for c in chunks) / len(chunks),
            success=False,
            error=error
        )
    
    return ProcessingResult(
        num_pages=len(documents),
        num_chunks=len(chunks),
        avg_chunk_size=sum(len(c.page_content) for c in chunks) / len(chunks),
        success=True
    )


def test_retrieval(
    query: str,
    vectorstore_path: str = FAISS_INDEX_PATH,
    k: int = 3
) -> List[Dict]:
    """Test retrieval from vector store."""
    vectorstore, error = load_vectorstore(vectorstore_path)
    
    if error:
        print(f"Error: {error}")
        return []
    
    results = vectorstore.similarity_search_with_score(query, k=k)
    
    retrieved = []
    for doc, score in results:
        retrieved.append({
            'content': doc.page_content[:300] + "...",
            'page': doc.metadata.get('page', 'N/A'),
            'chunk_index': doc.metadata.get('chunk_index', 'N/A'),
            'score': score
        })
    
    return retrieved


def get_retriever(vectorstore_path: str = FAISS_INDEX_PATH, k: int = 5):
    """Get a retriever from the vector store."""
    vectorstore, error = load_vectorstore(vectorstore_path)
    
    if error:
        raise FileNotFoundError(error)
    
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )


# Alternative: Create from raw text
def create_from_text(
    text_content: str,
    source_name: str = "fraud_report",
    save_path: str = FAISS_INDEX_PATH
) -> ProcessingResult:
    """Create vector store from raw text (fallback if PDF fails)."""
    doc = Document(
        page_content=text_content,
        metadata={"source": source_name, "page": 0}
    )
    
    chunks = chunk_documents([doc])
    vectorstore, error = create_vectorstore(chunks, save_path)
    
    return ProcessingResult(
        num_pages=1,
        num_chunks=len(chunks),
        avg_chunk_size=sum(len(c.page_content) for c in chunks) / len(chunks) if chunks else 0,
        success=error is None,
        error=error
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Process PDF for RAG")
    parser.add_argument("--test", type=str, help="Test query after processing")
    parser.add_argument("--reload", action="store_true", help="Force reprocess PDF")
    args = parser.parse_args()
    
    # Check if already processed
    if os.path.exists(FAISS_INDEX_PATH) and not args.reload:
        print("Vector store already exists. Use --reload to reprocess.")
        vectorstore, _ = load_vectorstore()
    else:
        print("Processing PDF...")
        result = process_pdf_complete()
        
        if result.success:
            print(f"\n✓ Processing successful!")
            print(f"  Pages: {result.num_pages}")
            print(f"  Chunks: {result.num_chunks}")
            print(f"  Avg chunk size: {result.avg_chunk_size:.0f} chars")
        else:
            print(f"\n✗ Processing failed: {result.error}")
            exit(1)
    
    # Test retrieval
    if args.test:
        print(f"\nTesting retrieval: '{args.test}'")
        results = test_retrieval(args.test)
        for i, r in enumerate(results):
            print(f"\nResult {i+1} (score: {r['score']:.4f}, page: {r['page']}):")
            print(f"  {r['content']}")
    else:
        # Default test queries
        test_queries = [
            "What are the main types of credit card fraud?",
            "How can fraud be prevented?",
        ]
        
        print("\nTesting retrieval...")
        for query in test_queries:
            print(f"\nQuery: {query}")
            results = test_retrieval(query, k=2)
            if results:
                print(f"  Top result (score: {results[0]['score']:.4f}): {results[0]['content'][:100]}...")
            else:
                print("  No results found")