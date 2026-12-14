import sys
import  src.ingestion as ingestor
from src.rag_pipeline import process_document 

def main():
    # print("Ai research assistant")
    # print(f"python version {sys.version}")
    # print("Environment setup successful")
    results = process_document("test.pdf")

    print("Total chunks:", len(results))

    for record in results[:2]:
        print("\nDocument:", record["document_name"])
        print("Page:", record["page_number"])
        print("Chunk:", record["text"][:100])
        print("Embedding dimensions:", len(record["embedding"]))

if __name__ == "__main__":
    main()
    # print(ingestor.extract_text_from_pdf("test.pdf"))
