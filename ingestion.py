
import hashlib
import json
import logging
from pathlib import Path

import faiss
import numpy as np
import pymupdf

from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


# 1. Configuration

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
STORAGE_DIR = BASE_DIR / "storage"
LOG_DIR = BASE_DIR / "logs"

MODEL_NAME = "all-MiniLM-L6-v2"

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_PAGES = 200
MAX_TEXT_LENGTH = 500_000

SUPPORTED_TYPES = {".pdf", ".txt"}

ACCESS_ROLES = {
    "public": ["employee", "hr", "admin"],
    "hr": ["hr", "admin"],
    "confidential": ["admin"]
}

STORAGE_DIR.mkdir(exist_ok=True, mode=0o700)
LOG_DIR.mkdir(exist_ok=True, mode=0o700)

logging.basicConfig(
    filename=LOG_DIR / "ingestion.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


# 2. Load embedding model

print("Loading embedding model...")

model = SentenceTransformer(
    MODEL_NAME,
    device="cpu"
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=100,
    separators=["\n\n", "\n", ". ", " ", ""]
)

# Fallback splitter for text exceeding model limits
token_splitter = RecursiveCharacterTextSplitter(
    chunk_size=model.max_seq_length - 2,
    chunk_overlap=20,
    length_function=lambda text: len(
        model.tokenizer.encode(
            text,
            add_special_tokens=False
        )
    )
)


# 3. File validation

def validate_file(path, access_level):

    allowed_dir = (
        DATA_DIR / access_level
    ).resolve()

    if path.is_symlink():
        raise ValueError("Symbolic links are not allowed")

    if not path.resolve().is_relative_to(allowed_dir):
        raise ValueError("Invalid file path")

    if not path.is_file():
        raise ValueError("Not a regular file")

    if path.suffix.lower() not in SUPPORTED_TYPES:
        raise ValueError("Unsupported file type")

    if path.stat().st_size > MAX_FILE_SIZE:
        raise ValueError("File exceeds 10 MB limit")

    if path.suffix.lower() == ".pdf":

        with path.open("rb") as file:
            if file.read(5) != b"%PDF-":
                raise ValueError("Invalid PDF signature")


# 4. Generate stable document ID

def get_document_id(path):

    source = str(path.relative_to(DATA_DIR))

    return hashlib.sha256(
        source.encode("utf-8")
    ).hexdigest()[:24]


# 5. Document parsing

def parse_document(path):

    pages = []

    if path.suffix.lower() == ".pdf":

        with pymupdf.open(str(path)) as doc:

            if doc.needs_pass:
                raise ValueError("Encrypted PDF")

            if len(doc) > MAX_PAGES:
                raise ValueError("PDF page limit exceeded")

            total_chars = 0

            for page_number, page in enumerate(
                doc, start=1
            ):

                text = page.get_text(
                    sort=True
                ).strip()

                total_chars += len(text)

                if total_chars > MAX_TEXT_LENGTH:
                    raise ValueError("Extracted text too large")

                if text:
                    pages.append({
                        "page": page_number,
                        "text": text
                    })

    elif path.suffix.lower() == ".txt":

        text = path.read_text(
            encoding="utf-8"
        ).strip()

        if len(text) > MAX_TEXT_LENGTH:
            raise ValueError("Text exceeds length limit")

        if text:
            pages.append({
                "page": None,
                "text": text
            })

    if not pages:
        raise ValueError("No readable text found")

    return pages


# 6. Chunking and metadata

def create_chunks(path, access_level):

    validate_file(path, access_level)

    document_id = get_document_id(path)

    pages = parse_document(path)

    records = []

    for page in pages:

        initial_chunks = splitter.split_text(
            page["text"]
        )

        chunks = []

        for chunk in initial_chunks:

            token_count = len(
                model.tokenizer.encode(chunk)
            )

            if token_count > model.max_seq_length:

                chunks.extend(
                    token_splitter.split_text(chunk)
                )

            else:
                chunks.append(chunk)

        for chunk_number, text in enumerate(chunks):

            if len(model.tokenizer.encode(text)) > model.max_seq_length:
                raise ValueError("Chunk exceeds model token limit")

            raw_id = (
                f"{document_id}:"
                f"{page['page']}:"
                f"{chunk_number}:"
                f"{text}"
            )

            chunk_id = hashlib.sha256(
                raw_id.encode("utf-8")
            ).hexdigest()[:24]

            records.append({
                "chunk_id": chunk_id,
                "document_id": document_id,
                "source": str(
                    path.relative_to(DATA_DIR)
                ),
                "page": page["page"],
                "chunk_number": chunk_number,
                "access_level": access_level,
                "allowed_roles": ACCESS_ROLES[access_level],
                "text": text
            })

    return records


# 7. Create and persist FAISS index

def build_index(records, access_level):

    dimension = model.get_sentence_embedding_dimension()

    index = faiss.IndexFlatIP(dimension)

    if records:

        texts = [
            record["text"]
            for record in records
        ]

        embeddings = model.encode(
            texts,
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        embeddings = np.ascontiguousarray(
            embeddings,
            dtype=np.float32
        )

        index.add(embeddings)

    output_dir = STORAGE_DIR / access_level

    output_dir.mkdir(
        exist_ok=True,
        mode=0o700
    )

    index_path = output_dir / "index.faiss"

    metadata_path = output_dir / "metadata.json"

    faiss.write_index(
        index,
        str(index_path)
    )

    metadata = {
        "embedding_model": MODEL_NAME,
        "dimension": dimension,
        "normalized": True,
        "records": records
    }

    with metadata_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=2,
            ensure_ascii=False
        )

    index_path.chmod(0o600)
    metadata_path.chmod(0o600)

    print(
        f"{access_level}: "
        f"{index.ntotal} chunks indexed"
    )

    logging.info(
        "Index built | level=%s | chunks=%s",
        access_level,
        index.ntotal
    )


# 8. Main ingestion pipeline

def ingest():

    total_chunks = 0

    for access_level in ACCESS_ROLES:

        folder = DATA_DIR / access_level

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        if folder.is_symlink():
            raise ValueError("Invalid data directory")

        records = []

        for path in sorted(folder.iterdir()):

            if path.is_dir():
                continue

            try:

                document_chunks = create_chunks(
                    path,
                    access_level
                )

                records.extend(document_chunks)

                logging.info(
                    "Document indexed | id=%s | chunks=%s",
                    get_document_id(path),
                    len(document_chunks)
                )

            except Exception as error:

                logging.warning(
                    "Document rejected | level=%s | reason=%s",
                    access_level,
                    type(error).__name__
                )

                print(
                    f"Skipped document in {access_level}: "
                    f"{type(error).__name__}"
                )

        build_index(
            records,
            access_level
        )

        total_chunks += len(records)

    print("\nIngestion completed.")
    print("Total indexed chunks:", total_chunks)


if __name__ == "__main__":

    ingest()
