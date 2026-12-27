import json
from pathlib import Path

from pypdf import PdfReader


BASE_DIR = Path(__file__).parent
DOCS_DIR = BASE_DIR / "docs"
OUTPUT_FILE = BASE_DIR / "chunks.json"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def load_documents():
    if not DOCS_DIR.exists():
        raise FileNotFoundError(f"Documents directory not found: {DOCS_DIR}")

    documents = []
    for path in sorted(DOCS_DIR.iterdir()):
        if path.suffix.lower() == ".pdf":
            reader = PdfReader(str(path))
            for page_number, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    documents.append(
                        {"source": f"{path.name} p{page_number}", "text": text}
                    )
        elif path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8").strip()
            if text:
                documents.append({"source": path.name, "text": text})

    if not documents:
        raise ValueError("No readable documents were loaded from the docs directory.")

    return documents


def _find_chunk_end(text, start, target_end, size):
    if target_end >= len(text):
        return target_end

    search_start = start + size * 3 // 4
    separators = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ")
    candidates = [
        (text.rfind(separator, search_start, target_end), separator)
        for separator in separators
    ]
    position, separator = max(candidates, key=lambda item: item[0])
    if position >= search_start:
        return position + len(separator)
    return target_end


def chunk(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if overlap < 0 or overlap >= size:
        raise ValueError("Overlap must be non-negative and smaller than chunk size.")
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        target_end = min(start + size, len(text))
        end = _find_chunk_end(text, start, target_end, size)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(text):
            break
        next_start = end - overlap
        while next_start < end and not text[next_start].isspace():
            next_start += 1
        while next_start < len(text) and text[next_start].isspace():
            next_start += 1
        if next_start <= start:
            raise ValueError("Chunk boundaries did not advance.")
        start = next_start

    return chunks


def create_chunks():
    documents = load_documents()
    records = []

    for document in documents:
        for index, text in enumerate(chunk(document["text"])):
            records.append(
                {
                    "id": f"{document['source']}#{index}",
                    "source": document["source"],
                    "text": text,
                }
            )

    if not records:
        raise ValueError("No chunks were generated.")

    OUTPUT_FILE.write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Generated {len(records)} chunks from {len(documents)} document pages.")
    print(f"Saved chunks to {OUTPUT_FILE}")
    return records


if __name__ == "__main__":
    create_chunks()
