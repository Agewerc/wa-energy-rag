"""
Ingestion pipeline: Load PDFs → chunk text → embed → store in ChromaDB.
Run this after download_data.py to build the vector store.
"""

import os
import chromadb
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")
COLLECTION_NAME = "wa_energy_docs"


def load_pdfs(data_dir: str) -> list:
    """Load all PDFs from the data directory."""
    documents = []
    pdf_files = sorted([f for f in os.listdir(data_dir) if f.endswith(".pdf")])

    if not pdf_files:
        print("No PDF files found in data directory.")
        return documents

    for filename in pdf_files:
        filepath = os.path.join(data_dir, filename)
        print(f"  Loading: {filename}")
        try:
            loader = PyMuPDFLoader(filepath)
            docs = loader.load()
            # Add source filename as metadata
            for doc in docs:
                doc.metadata["source_file"] = filename
                doc.metadata["source_name"] = filename.replace("_", " ").replace(".pdf", "")
            documents.extend(docs)
        except Exception as e:
            print(f"  [ERROR] Failed to load {filename}: {e}")

    return documents


def chunk_documents(documents: list) -> list:
    """Split documents into chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    return chunks


def build_vector_store(chunks: list) -> chromadb.Collection:
    """Embed chunks and store in ChromaDB."""
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Delete existing collection if it exists
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Process in batches (ChromaDB has batch size limits)
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        collection.add(
            documents=[chunk.page_content for chunk in batch],
            metadatas=[
                {
                    "source_file": chunk.metadata.get("source_file", "unknown"),
                    "source_name": chunk.metadata.get("source_name", "unknown"),
                    "page": chunk.metadata.get("page", 0),
                }
                for chunk in batch
            ],
            ids=[f"chunk_{i + j}" for j in range(len(batch))],
        )
        print(f"  Indexed batch {i // batch_size + 1}/{(len(chunks) - 1) // batch_size + 1}")

    return collection


def ingest():
    """Run the full ingestion pipeline."""
    print("Step 1: Loading PDFs...")
    documents = load_pdfs(DATA_DIR)
    print(f"  Loaded {len(documents)} pages from PDFs\n")

    if not documents:
        print("No documents to process. Run download_data.py first.")
        return

    print("Step 2: Chunking documents...")
    chunks = chunk_documents(documents)
    print(f"  Created {len(chunks)} chunks\n")

    print("Step 3: Building vector store...")
    collection = build_vector_store(chunks)
    print(f"  Stored {collection.count()} vectors in ChromaDB\n")

    print("Done! Vector store ready at:", CHROMA_DIR)


if __name__ == "__main__":
    ingest()
