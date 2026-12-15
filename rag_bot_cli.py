"""
=============================================================================
Dhan Saathi - Agricultural RAG Advisory Bot (CLI)
=============================================================================
Powered by:
- Knowledge Base: 22 Curated Rice Guides (11 ICAR-NRRI Diseases, 4 DWR Weedy Rice, 7 Growth Stages & Yield)
- Vector Database: Pinecone (Serverless) + Pinecone Inference Embeddings
- LLM: Groq (openai/gpt-oss-20b / Llama-3.3-70b-versatile)
=============================================================================
"""

import argparse
import os
import sys
import time

from prog_utils.rag_bot import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_INDEX_NAME,
    DEFAULT_TOP_K,
    EMBED_MODEL,
    SUPPORTED_LANGUAGES,
    RagConfigurationError,
    build_retrieval_query,
    detect_index_config,
    initialize_rag_clients,
    resolve_api_keys,
    retrieve_context,
    stream_rag_answer,
)


def get_api_keys():
    """Retrieves API keys from environment or interactive prompt."""
    pinecone_key, groq_key = resolve_api_keys()
    if not pinecone_key:
        pinecone_key = input("Enter your PINECONE_API_KEY: ").strip()
        if not pinecone_key:
            print("❌ Pinecone API Key is required.")
            sys.exit(1)

    if not groq_key:
        groq_key = input("Enter your GROQ_API_KEY: ").strip()
        if not groq_key:
            print("❌ Groq API Key is required.")
            sys.exit(1)

    return pinecone_key, groq_key


def print_banner(index_name: str, model: str, language: str, vector_count: int, index_config=None):
    """Prints the CLI start banner."""
    lang_label = SUPPORTED_LANGUAGES.get(language, "English")
    embed_label = (index_config or {}).get("embed_model", EMBED_MODEL)
    mode_labels = {
        "documents": "Documents API",
        "records": "Records API",
        "vectors": "Vectors API",
    }
    mode_key = (index_config or {}).get("api_mode") or (
        "documents" if (index_config or {}).get("is_document_index") else "vectors"
    )
    api_mode = mode_labels.get(mode_key, "Vectors API")
    print("\n" + "=" * 72)
    print("   🌾  DHAN SAATHI - PRECISION RICE ADVISORY RAG BOT (CLI)  🌾")
    print("=" * 72)
    print(f" • Vector Store : Pinecone Serverless ('{index_name}', {vector_count} records, {api_mode})")
    print(f" • Embedding    : {embed_label} (1024-dim)")
    print(f" • LLM Engine   : Groq / {model}")
    print(f" • Language     : {lang_label} ({language})")
    print(" • Knowledge    : 11 Rice Diseases + 4 Weedy Rice + 7 Growth Stage & Yield Guides")
    print("=" * 72)
    print("Commands:")
    print(" - Type your agricultural question and press Enter.")
    print(" - 'sources'       : Toggle retrieved source citations.")
    print(" - 'lang en|hi|mr' : Switch response language (English, Hindi, Marathi).")
    print(" - 'reset'         : Clear conversation memory.")
    print(" - 'clear'         : Clear the terminal screen.")
    print(" - 'help'          : Show commands.")
    print(" - 'exit' / 'quit' : Close the session.")
    print("=" * 72 + "\n")


def run_query(
    pc,
    index,
    groq_client,
    query: str,
    chat_history: list,
    top_k: int,
    model: str,
    language: str,
    show_sources: bool,
    index_config=None,
):
    """Retrieve context, stream grounded response, and append turn to history."""
    print("🔎 Searching Dhan Saathi knowledge base in Pinecone...", end="", flush=True)
    start_time = time.time()
    retrieval_query = build_retrieval_query(query, chat_history=chat_history)
    context, sources = retrieve_context(
        pc,
        index,
        retrieval_query,
        top_k=top_k,
        index_config=index_config,
    )
    search_duration = time.time() - start_time
    print(f" (Found {len(sources)} context blocks in {search_duration:.2f}s)")

    if not context:
        print("\n⚠️ No relevant advisory content found in the knowledge base.")
        print("Please try rephrasing your question or consult your local KVK officer (1800-180-1551).")
        return

    print("\n🌾 Dhan Saathi:")
    print("-" * 72)
    collected_text = []
    for token in stream_rag_answer(
        groq_client=groq_client,
        query=query,
        context=context,
        model=model,
        chat_history=chat_history,
        language=language,
    ):
        print(token, end="", flush=True)
        collected_text.append(token)
    print("\n" + "-" * 72)

    answer = "".join(collected_text).strip()
    if answer:
        chat_history.append({"role": "user", "content": query})
        chat_history.append({"role": "assistant", "content": answer})

    if show_sources and sources:
        print("📚 Sources Consulted:")
        for s in sources:
            print(f"   • {s['title']} [{s['section']}] (Score: {s['score']:.3f}) -> {s['source']}")


def main():
    parser = argparse.ArgumentParser(description="Dhan Saathi Agricultural RAG Advisory CLI")
    parser.add_argument("-q", "--query", help="Run a single question non-interactively and exit.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of Pinecone chunks to retrieve.")
    parser.add_argument("--model", default=DEFAULT_GROQ_MODEL, help="Groq LLM model name.")
    parser.add_argument("--lang", default="en", choices=list(SUPPORTED_LANGUAGES.keys()), help="Response language.")
    parser.add_argument("--index-name", default=DEFAULT_INDEX_NAME, help="Pinecone index name.")
    parser.add_argument("--no-sources", action="store_true", help="Hide source citations.")
    args = parser.parse_args()

    pinecone_key, groq_key = get_api_keys()
    print("⏳ Connecting to Pinecone & Groq...")
    try:
        pc, index, groq_client, vector_count = initialize_rag_clients(
            pinecone_key=pinecone_key,
            groq_key=groq_key,
            index_name=args.index_name,
        )
        index_config = detect_index_config(pc, index_name=args.index_name)
    except RagConfigurationError as exc:
        print(f"❌ Configuration Error: {exc}")
        sys.exit(1)

    if vector_count == 0:
        print(f"⚠️ Warning: Pinecone index '{args.index_name}' currently has 0 vectors.")
        print("   Run 'python ingest_to_pinecone.py' to populate the knowledge base.")

    chat_history = []
    show_sources = not args.no_sources
    language = args.lang

    if args.query:
        run_query(
            pc=pc,
            index=index,
            groq_client=groq_client,
            query=args.query,
            chat_history=chat_history,
            top_k=args.top_k,
            model=args.model,
            language=language,
            show_sources=show_sources,
            index_config=index_config,
        )
        return

    print_banner(args.index_name, args.model, language, vector_count, index_config=index_config)

    while True:
        try:
            query = input("\n🧑‍🌾 Farmer > ").strip()
            if not query:
                continue

            lowered = query.lower()
            if lowered in ("exit", "quit", "q"):
                print("\n👋 Thank you for using Dhan Saathi. May your fields prosper!\n")
                break

            if lowered == "clear":
                os.system("cls" if os.name == "nt" else "clear")
                print_banner(args.index_name, args.model, language, vector_count, index_config=index_config)
                continue

            if lowered == "help":
                print_banner(args.index_name, args.model, language, vector_count, index_config=index_config)
                continue

            if lowered == "reset":
                chat_history.clear()
                print("🧹 Conversation memory cleared.")
                continue

            if lowered == "sources":
                show_sources = not show_sources
                print(f"ℹ️  Retrieved source citations toggled: {'ON' if show_sources else 'OFF'}")
                continue

            if lowered.startswith("lang "):
                requested = lowered.split(maxsplit=1)[1].strip()
                if requested in SUPPORTED_LANGUAGES:
                    language = requested
                    print(f"🌐 Response language set to: {SUPPORTED_LANGUAGES[language]} ({language})")
                else:
                    print(f"⚠️ Unsupported language '{requested}'. Choose from: {', '.join(SUPPORTED_LANGUAGES)}")
                continue

            run_query(
                pc=pc,
                index=index,
                groq_client=groq_client,
                query=query,
                chat_history=chat_history,
                top_k=args.top_k,
                model=args.model,
                language=language,
                show_sources=show_sources,
                index_config=index_config,
            )

        except KeyboardInterrupt:
            print("\n\n👋 Session interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error processing query: {e}")


if __name__ == "__main__":
    main()
