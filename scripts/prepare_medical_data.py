import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

try:
    import pymupdf as fitz  # PyMuPDF modern import
except ImportError:
    import fitz  # PyMuPDF legacy import
import tiktoken
from sklearn.model_selection import train_test_split


def normalize_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_valid_chunk(text: str) -> bool:
    """
    Check if chunk is valid (not mostly dots/spaces).
    Filters out chunks with excessive patterns like ". . . . . . . ."
    """
    if not text or len(text) < 20:
        return False
    
    # Check for excessive dot patterns (. . . . . etc)
    dot_pattern = re.findall(r"(\.\s+)+\.", text)
    if dot_pattern:
        dot_sequence_length = sum(len(m) for m in dot_pattern) * 2  # Rough estimate
        if dot_sequence_length / len(text) > 0.3:  # If >30% is dots
            return False
    
    # Check for chunks that are mostly dots
    text_without_spaces = text.replace(" ", "").replace(".", "")
    if len(text_without_spaces) < 10:  # Very little actual content
        return False
    
    return True


def read_pdf_text(pdf_path: Path) -> str:
    chunks: List[str] = []
    with fitz.open(pdf_path) as doc:
        for page in doc:
            page_text = page.get_text("text")
            if page_text:
                chunks.append(page_text)
    return normalize_text("\n".join(chunks))


def chunk_text_by_tokens(
    text: str,
    tokenizer,
    chunk_size: int,
    chunk_overlap: int,
) -> List[str]:
    token_ids = tokenizer.encode(text)
    if not token_ids:
        return []

    stride = max(1, chunk_size - chunk_overlap)
    output: List[str] = []
    for start in range(0, len(token_ids), stride):
        end = min(start + chunk_size, len(token_ids))
        chunk = tokenizer.decode(token_ids[start:end]).strip()
        if chunk:
            output.append(chunk)
        if end >= len(token_ids):
            break
    return output


def build_corpus(
    pdf_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
) -> List[Dict[str, str]]:
    enc = tiktoken.get_encoding("cl100k_base")
    records: List[Dict[str, str]] = []

    pdf_files = sorted(pdf_dir.glob("*.pdf*"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF found in {pdf_dir}")

    global_id = 0
    filtered_count = 0
    for pdf_file in pdf_files:
        text = read_pdf_text(pdf_file)
        text_chunks = chunk_text_by_tokens(text, enc, chunk_size, chunk_overlap)
        for i, chunk in enumerate(text_chunks):
            # Filter out invalid chunks (with too many dots, etc.)
            if not is_valid_chunk(chunk):
                filtered_count += 1
                continue
            
            records.append(
                {
                    "doc_id": f"doc_{global_id:07d}",
                    "source_pdf": pdf_file.name,
                    "chunk_id_in_pdf": i,
                    "text": chunk,
                }
            )
            global_id += 1
    
    if filtered_count > 0:
        print(f"Filtered out {filtered_count} invalid chunks (dots/garbage)")
    
    return records


def deduplicate_qa(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    seen = set()
    deduped = []
    for row in rows:
        question = normalize_text(row.get("input", ""))
        answer = normalize_text(row.get("output", ""))
        if not question or not answer:
            continue
        key = (question.lower(), answer.lower())
        if key in seen:
            continue
        seen.add(key)
        deduped.append({"question": question, "answer": answer})
    return deduped


def write_jsonl(path: Path, rows: List[Dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare medical RAG corpus and QA splits")
    parser.add_argument("--pdf-dir", type=Path, default=Path("data/Cours_médecine"))
    parser.add_argument(
        "--qa-path",
        type=Path,
        default=Path("data/Questions/medical_meadow_wikidoc_medical_flashcards.json"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/rag"))
    parser.add_argument("--chunk-size", type=int, default=700)
    parser.add_argument("--chunk-overlap", type=int, default=140)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("[1/3] Building chunked corpus from PDFs...")
    corpus = build_corpus(args.pdf_dir, args.chunk_size, args.chunk_overlap)
    write_jsonl(args.out_dir / "chunks.jsonl", corpus)
    print(f"Created {len(corpus)} chunks")

    print("[2/3] Loading and deduplicating medical_meadow QA...")
    with args.qa_path.open("r", encoding="utf-8") as f:
        raw_qa = json.load(f)
    qa_rows = deduplicate_qa(raw_qa)
    print(f"Kept {len(qa_rows)} unique QA pairs")

    print("[3/3] Creating train/val/test split (70/15/15)...")
    train_rows, temp_rows = train_test_split(
        qa_rows,
        test_size=0.30,
        random_state=args.seed,
        shuffle=True,
    )
    val_rows, test_rows = train_test_split(
        temp_rows,
        test_size=0.50,
        random_state=args.seed,
        shuffle=True,
    )

    write_jsonl(args.out_dir / "qa_train.jsonl", train_rows)
    write_jsonl(args.out_dir / "qa_val.jsonl", val_rows)
    write_jsonl(args.out_dir / "qa_test.jsonl", test_rows)

    summary = {
        "chunks": len(corpus),
        "qa_total": len(qa_rows),
        "qa_train": len(train_rows),
        "qa_val": len(val_rows),
        "qa_test": len(test_rows),
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Done")


if __name__ == "__main__":
    main()
