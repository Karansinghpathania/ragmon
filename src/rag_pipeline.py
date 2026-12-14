import os
import src.ingestion as ingestor
import src.chunking as chunker
from src.embeddings import EmbeddingService


def process_document(
    file_path: str,
    embedding_service: EmbeddingService | None = None,
) -> list[dict]:
    """Return chunks of a PDF with embeddings and document/page metadata."""

    document_name = os.path.basename(file_path)
    pages = ingestor.extract_text_from_pdf(file_path)

    chunk_records = []
    for page in pages:
        for chunk_index, chunk in enumerate(chunker.chunk_text(page["text"])):
            chunk_records.append({
                "document_name": document_name,
                "page_number": page["page_number"],
                "chunk_index": chunk_index,
                "text": chunk,
            })

    if not chunk_records:
        return []

    # Loading the model is slow, so callers processing many files should pass one in.
    if embedding_service is None:
        embedding_service = EmbeddingService()

    embeddings = embedding_service.generate_embeddings(
        [record["text"] for record in chunk_records]
    )

    for record, embedding in zip(chunk_records, embeddings):
        record["embedding"] = embedding

    return chunk_records
