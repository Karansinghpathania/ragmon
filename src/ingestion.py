import pymupdf

def extract_text_from_pdf(file_path: str) -> list[dict]:
    """Extract text page by page from a pdf"""

    pages = []
    with pymupdf.open(file_path) as doc:
        for page_number , page in enumerate(doc , start=1):
            text = page.get_text()

            pages.append({
                "page_number" : page_number,
                "text" : text
            })

    return pages