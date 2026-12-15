"""
=============================================================================
Dhan Saathi Knowledge Base - Pinecone Vector DB Ingestion Script
=============================================================================
This script:
1. Reads all 22 curated markdown files (11 diseases + 4 weedy rice + 7 growth stages & yield guides).
2. Performs section-aware markdown chunking (keeping predisposing factors,
   dosages, and safety instructions intact).
3. Connects to Pinecone (via PINECONE_API_KEY).
4. Creates a Pinecone Serverless Index (default: 'dhan-saathi-rice-kb').
5. Embeds chunks using Pinecone Integrated Inference (multilingual-e5-large)
   or local sentence-transformers, and upserts all vectors with rich metadata.
6. Runs a verification query to validate semantic search.
=============================================================================
"""

import argparse
import os
import re
import glob
import time
from typing import Callable, List, Dict, Optional

# Optional: Load environment variables from .env file
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    if os.path.exists(".env"):
        with open(".env", "r", encoding="utf-8") as _env_file:
            for _line in _env_file:
                _line = _line.strip()
                if _line and not _line.startswith("#") and "=" in _line:
                    _k, _v = _line.split("=", 1)
                    os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))


INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "dhan-saathi-rice-kb")
DEFAULT_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "__default__")
EMBED_MODEL = "multilingual-e5-large"  # 1024 dimensions on Pinecone Inference
EMBED_DIMENSION = 1024


def parse_markdown_file(file_path: str) -> List[Dict]:
    """
    Parses a single markdown document into logical, section-aware text chunks.
    Preserves document title, category, pathogen, and section context.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Extract title from first # Header
    title_match = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else os.path.basename(file_path)

    # Extract category if present
    category_match = re.search(r"\*\*Category\*\*:\s*([^\n]+)", content)
    category = category_match.group(1).strip() if category_match else "General Agronomy"

    # Extract causal agent if present
    causal_match = re.search(r"\*\*Causal Agent[^\*]*\*\*:\s*([^\n]+)", content)
    causal = causal_match.group(1).strip() if causal_match else ""

    # Split on major section headings (## and ###)
    sections = re.split(r"\n(?=#{2,3}\s+)", content)
    
    chunks = []
    for i, sec in enumerate(sections):
        sec = sec.strip()
        if not sec:
            continue
            
        # Get section heading
        heading_match = re.match(r"^#{2,3}\s+(.+)$", sec, re.MULTILINE)
        section_name = heading_match.group(1).strip() if heading_match else ("Overview" if i == 0 else f"Section {i}")
        
        # Skip pure visual image galleries with no diagnostic text
        if "Visual Reference" in section_name or "Field Symptoms" in section_name:
            text_without_images = re.sub(r"!\[.*?\]\(.*?\)", "", sec).replace("-", "").replace("#", "").strip()
            if len(text_without_images) < 40:
                continue

        # Strip image markdown tags from text payload for dense text embeddings
        clean_sec = re.sub(r"!\[.*?\]\(.*?\)", "", sec).strip()
        
        # Require meaningful content (at least 50 alphanumeric characters)
        alnum_chars = len(re.findall(r"\w", clean_sec))
        if alnum_chars < 50:
            continue
            
        doc_id = os.path.splitext(os.path.basename(file_path))[0]
        sanitized_sec = re.sub(r'[^a-zA-Z0-9]+', '_', section_name).strip('_').lower()
        chunk_id = f"{doc_id}_{i}_{sanitized_sec}"[:64]
        
        header_context = f"Document: {title}"
        if causal:
            header_context += f" | Pathogen: {causal}"
        header_context += f" | Category: {category} | Section: {section_name}\n\n"
        
        chunk_payload = header_context + clean_sec
        
        chunks.append({
            "id": chunk_id,
            "title": title,
            "category": category,
            "causal_agent": causal,
            "section": section_name,
            "source": os.path.relpath(file_path, ".").replace("\\", "/"),
            "text": chunk_payload
        })
    return chunks


def load_all_markdown_chunks(base_dir: str = ".") -> List[Dict]:
    """Scans and parses all curated rice disease, weedy rice, and growth/yield markdown files."""
    files = sorted(glob.glob(os.path.join(base_dir, "Knowledge_advisory", "disease_guides", "*.md")))

    all_chunks = []
    for file_path in files:
        if os.path.basename(file_path) == "README.md":
            continue
        chunks = parse_markdown_file(file_path)
        all_chunks.extend(chunks)
        print(f"  ✓ Processed: {os.path.basename(file_path):45} -> {len(chunks)} chunks")

    return all_chunks


def ingest_to_pinecone(
    chunks: List[Dict],
    api_key: Optional[str] = None,
    index_name: str = INDEX_NAME,
    verify: bool = True,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> int:
    """Connects to Pinecone, provisions the index, embeds chunks, and upserts."""
    api_key = (api_key or os.getenv("PINECONE_API_KEY") or "").strip()
    if not api_key:
        api_key = input("Enter your Pinecone API Key: ").strip()
        if not api_key:
            raise ValueError("PINECONE_API_KEY is required to connect to Pinecone.")

    try:
        from pinecone import Pinecone, ServerlessSpec
    except ImportError:
        raise ImportError(
            "Pinecone client library is not installed.\n"
            "Please install it using: pip install pinecone"
        )

    print(f"\n[1/4] Connecting to Pinecone...")
    pc = Pinecone(api_key=api_key)

    # 1. Create Serverless Index if it doesn't already exist
    existing_indexes = [idx["name"] for idx in pc.list_indexes()]
    if index_name not in existing_indexes:
        print(f"[2/4] Index '{index_name}' not found. Creating Pinecone Serverless Index...")
        pc.create_index(
            name=index_name,
            dimension=EMBED_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        print(f"      Waiting for index '{index_name}' to initialize...")
        while not pc.describe_index(index_name).status['ready']:
            time.sleep(2)
        print(f"  ✓ Index '{index_name}' created and ready.")
    else:
        print(f"[2/4] Found existing index '{index_name}'. Reusing it.")

    index = pc.Index(index_name)
    from prog_utils.rag_bot import detect_index_config

    index_config = detect_index_config(pc, index_name=index_name, namespace=DEFAULT_NAMESPACE)
    api_mode = index_config.get("api_mode", "vectors")
    embed_field = index_config.get("embed_field", "chunk_text")

    if api_mode == "documents":
        print(f"[3/4] Detected document-schema index (embed field: '{embed_field}'). Upserting {len(chunks)} documents...")
        batch_size = 16
        total_upserted = 0

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            documents = [
                {
                    "_id": record["id"],
                    "title": record["title"],
                    embed_field: record["text"],
                    "category": record["category"],
                    "causal_agent": record["causal_agent"],
                    "section": record["section"],
                    "source": record["source"],
                }
                for record in batch
            ]
            index.documents.upsert(namespace=DEFAULT_NAMESPACE, documents=documents)
            total_upserted += len(documents)
            if progress_callback:
                progress_callback(total_upserted, len(chunks))
            print(f"      Upserted {total_upserted}/{len(chunks)} documents...")

        print(f"  ✓ Successfully upserted {total_upserted} documents into Pinecone index '{index_name}' (namespace: '{DEFAULT_NAMESPACE}').")

        if verify:
            from pinecone import EmbedQuery

            print("\n[4/4] Waiting briefly for indexing and running semantic search test...")
            time.sleep(3)
            sample_query = "What fungicide and water quantity should I spray for brown spot disease?"
            print(f"      Test Query: '{sample_query}'")

            results = index.documents.search(
                namespace=DEFAULT_NAMESPACE,
                top_k=2,
                score_by=[EmbedQuery(field=embed_field, query=sample_query)],
                include_fields=["title", embed_field, "section", "source"],
            )

            print("\n--- Top Retrieved Results from Document DB ---")
            for doc in getattr(results, "matches", []) or []:
                score = float(getattr(doc, "score", 0.0) or 0.0)
                print(f"\n[Score: {score:.4f}] {doc.get('title', 'Unknown')} ({doc.get('section', 'General')})")
                print(f"Source: {doc.get('source', '')}")
                snippet = doc.get(embed_field, "")
                print(f"Snippet:\n{snippet[:250]}...")

        return total_upserted

    if api_mode == "records":
        print(f"[3/4] Detected integrated-inference Records index (embed field: '{embed_field}'). Upserting {len(chunks)} records...")
        batch_size = 32
        total_upserted = 0

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            records = [
                {
                    "_id": record["id"],
                    "title": record["title"],
                    embed_field: record["text"],
                    "category": record["category"],
                    "causal_agent": record["causal_agent"],
                    "section": record["section"],
                    "source": record["source"],
                }
                for record in batch
            ]
            index.upsert_records(namespace=DEFAULT_NAMESPACE, records=records)
            total_upserted += len(records)
            if progress_callback:
                progress_callback(total_upserted, len(chunks))
            print(f"      Upserted {total_upserted}/{len(chunks)} records...")

        print(f"  ✓ Successfully upserted {total_upserted} records into Pinecone index '{index_name}' (namespace: '{DEFAULT_NAMESPACE}').")

        if verify:
            print("\n[4/4] Waiting briefly for indexing and running semantic search test...")
            time.sleep(3)
            sample_query = "What fungicide and water quantity should I spray for brown spot disease?"
            results = index.search(
                namespace=DEFAULT_NAMESPACE,
                top_k=2,
                inputs={"text": sample_query},
                fields=["title", embed_field, "section", "source"],
            )
            hits = getattr(getattr(results, "result", None), "hits", []) or []
            print("\n--- Top Retrieved Results from Records DB ---")
            for hit in hits:
                fields = getattr(hit, "fields", None) or {}
                score = float(getattr(hit, "score", None) or getattr(hit, "_score", 0.0) or 0.0)
                print(f"\n[Score: {score:.4f}] {fields.get('title', 'Unknown')} ({fields.get('section', 'General')})")
                print(f"Source: {fields.get('source', '')}")
                print(f"Snippet:\n{fields.get(embed_field, '')[:250]}...")

        return total_upserted

    # 2. Legacy Vectors API: Embed and Upsert in Batches using Pinecone Inference
    print(f"[3/4] Generating embeddings and upserting {len(chunks)} chunks...")
    batch_size = 32
    total_upserted = 0

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        texts = [c["text"] for c in batch]

        # Use Pinecone Inference API to embed chunks
        # model="multilingual-e5-large" creates 1024-dim dense vectors
        embeddings = pc.inference.embed(
            model=EMBED_MODEL,
            inputs=texts,
            parameters={"input_type": "passage", "truncate": "END"}
        )

        vectors_to_upsert = []
        for j, record in enumerate(batch):
            vector_values = embeddings[j]["values"]
            metadata = {
                "text": record["text"],
                "title": record["title"],
                "category": record["category"],
                "causal_agent": record["causal_agent"],
                "section": record["section"],
                "source": record["source"]
            }
            vectors_to_upsert.append({
                "id": record["id"],
                "values": vector_values,
                "metadata": metadata
            })

        index.upsert(vectors=vectors_to_upsert)
        total_upserted += len(vectors_to_upsert)
        if progress_callback:
            progress_callback(total_upserted, len(chunks))
        print(f"      Upserted {total_upserted}/{len(chunks)} chunks...")

    print(f"  ✓ Successfully stored {total_upserted} vector embeddings in Pinecone index '{index_name}'.")

    # 3. Verification Query
    if verify:
        print(f"\n[4/4] Running semantic search test...")
        sample_query = "What fungicide and water quantity should I spray for brown spot disease?"
        print(f"      Test Query: '{sample_query}'")

        query_embedding = pc.inference.embed(
            model=EMBED_MODEL,
            inputs=[sample_query],
            parameters={"input_type": "query"}
        )[0]["values"]

        results = index.query(
            vector=query_embedding,
            top_k=2,
            include_metadata=True
        )

        print("\n--- Top Retrieved Results from Vector DB ---")
        for match in results["matches"]:
            score = match["score"]
            meta = match["metadata"]
            print(f"\n[Score: {score:.4f}] {meta['title']} ({meta['section']})")
            print(f"Source: {meta['source']}")
            print(f"Snippet:\n{meta['text'][:250]}...")

    return total_upserted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest Dhan Saathi markdown knowledge base into Pinecone.")
    parser.add_argument("-y", "--yes", action="store_true", help="Proceed with Pinecone upsert without interactive prompt.")
    parser.add_argument("--dry-run", action="store_true", help="Parse and validate markdown chunks only, without calling Pinecone.")
    parser.add_argument("--index-name", default=INDEX_NAME, help="Target Pinecone index name.")
    args = parser.parse_args()

    print("=================================================================")
    print(" Dhan Saathi: Markdown Knowledge Base -> Pinecone Ingestion")
    print("=================================================================")
    chunks = load_all_markdown_chunks()
    print(f"\nTotal high-quality chunks parsed: {len(chunks)}")

    if args.dry_run:
        print("\nDry run complete. No vectors were uploaded to Pinecone.")
    elif args.yes:
        ingest_to_pinecone(chunks, index_name=args.index_name)
    else:
        proceed = input("\nDo you want to connect to Pinecone and upsert these chunks now? (y/n): ").strip().lower()
        if proceed == 'y':
            ingest_to_pinecone(chunks, index_name=args.index_name)
        else:
            print("\nIngestion cancelled. You can run this script anytime once your PINECONE_API_KEY is ready:")
            print("  python ingest_to_pinecone.py")
