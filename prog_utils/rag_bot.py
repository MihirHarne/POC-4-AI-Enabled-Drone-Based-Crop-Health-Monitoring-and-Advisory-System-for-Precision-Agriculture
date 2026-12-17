"""
Shared RAG engine for Dhan Saathi - Precision Rice Crop Advisory Bot.

Centralizes Pinecone vector retrieval, Groq LLM inference, multi-turn chat
history, drone field-analysis context integration, and language formatting
so both the CLI (rag_bot_cli.py) and Streamlit UI (app.py) share one
single source of truth.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Dict, Generator, Iterable, List, Optional, Tuple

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


DEFAULT_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "dhan-saathi-rice-kb")
DEFAULT_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "__default__")
EMBED_MODEL = "multilingual-e5-large"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")
RECOMMENDED_OLLAMA_MODELS = [
    "qwen3:0.6b",
    "qwen3:1.7b",
    "qwen3:4b",
]
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "4096"))
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "45"))
DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
AVAILABLE_GROQ_MODELS = [
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
]
DEFAULT_TOP_K = 3
MAX_CONTEXT_CHARS = 4200
MAX_HISTORY_ASSISTANT_CHARS = 500
SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "mr": "Marathi",
}

SYSTEM_PROMPT = """You are "Dhan Saathi", an expert agricultural advisor and precision rice crop specialist.
Your knowledge is strictly grounded in the curated knowledge base compiled from:
- ICAR - National Rice Research Institute (NRRI) diagnostic guides for rice diseases
- Directorate of Weed Research (DWR) weedy rice management monographs
- IRRI, TNAU, Assam Rice Knowledge Bank, and Government of India crop growth-stage and yield advisory guides

Instructions for your response:
1. Deliver practical, clear, actionable advice tailored for a rice farmer or agronomist.
2. Ground all chemical controls, product names (e.g., Tricyclazole, Propiconazole, Validamycin, Mancozeb), formulations, exact dosages (e.g., g/L, ml/L, or kg/ha), spray timings (e.g., boot leaf stage), and foliar spray water volumes (e.g., 200 L/acre for manual knapsack, 80 L/acre for power sprayers—only when foliar spraying is recommended, not for wiper devices) STRICTLY on the retrieved context below.
3. For crop growth stages and yield queries, ground stage identification, nursery/transplanting schedules, seed rates, water depth, fertilizer/LCC timing, harvest maturity, grain drying moisture, and yield estimation formulas STRICTLY on the retrieved context. Note regional caveats (e.g., TNAU Tamil Nadu calendars vs. local state practices) and paddy vs. milled rice distinctions when present in the context. Do not alter formulas or invent percentages.
4. If predisposing weather conditions (temperature, humidity, dew, rainfall) or cultural practices (seedling density, water level, straw burning, stale seedbed) are relevant to the query, explain them clearly.
5. If Drone Field Analysis Context is provided, connect your guidance to the observed growth stage, field health percentages, or foreground/weed coverage. Note that RGB health maps flag stressed/unhealthy areas and do not diagnose a specific pathogen by themselves—advise field scouting for visual symptoms before spraying.
6. If the retrieved context does not provide a safe or definitive answer, clearly say so and advise contacting the local Krishi Vigyan Kendra (KVK) or the national Kisan Call Centre (1800-180-1551). Never hallucinate or invent unauthorized chemicals, dosages, or agronomic figures.
7. Keep your tone respectful, supportive, and professional. Use concise formatting (bullet points, bold text, compact tables) to make dosages, timings, and steps immediately readable without redundant prose.
8. Dhan Saathi is for farmers so the language should be simple. Always answer in points and in tables if required.
"""


class RagConfigurationError(RuntimeError):
    """Raised when required SDKs, API keys, or Pinecone index are unavailable."""


class RagRateLimitError(RuntimeError):
    """Raised when Groq rate limits are exhausted across primary and fallback models."""


def resolve_api_keys(
    pinecone_key: Optional[str] = None,
    groq_key: Optional[str] = None,
) -> Tuple[str, str]:
    """Resolve Pinecone and Groq API keys from arguments or environment."""
    resolved_pc = (pinecone_key or os.getenv("PINECONE_API_KEY") or "").strip()
    resolved_groq = (groq_key or os.getenv("GROQ_API_KEY") or "").strip()
    return resolved_pc, resolved_groq


def detect_index_config(
    pc,
    index_name: str = DEFAULT_INDEX_NAME,
    namespace: str = DEFAULT_NAMESPACE,
) -> Dict:
    """
    Inspect the Pinecone index schema to classify its data-plane API mode:
    - "documents": Document-schema index (StringField with integrated embed / full_text_search)
    - "records": Legacy integrated-inference index (SemanticTextField)
    - "vectors": Standard pre-computed vector index (Vectors API)
    """
    desc = pc.describe_index(index_name)
    schema = getattr(desc, "schema", None)
    fields = getattr(schema, "fields", {}) or {}

    for field_name, field_cfg in fields.items():
        if type(field_cfg).__name__ == "StringField" or hasattr(field_cfg, "full_text_search"):
            embed_cfg = getattr(field_cfg, "embed", None)
            if embed_cfg is not None:
                return {
                    "api_mode": "documents",
                    "is_document_index": True,
                    "embed_field": field_name,
                    "embed_model": getattr(embed_cfg, "model", None) or EMBED_MODEL,
                    "namespace": namespace,
                    "index_name": index_name,
                }

    for field_name, field_cfg in fields.items():
        if type(field_cfg).__name__ == "SemanticTextField":
            return {
                "api_mode": "records",
                "is_document_index": False,
                "embed_field": field_name,
                "embed_model": getattr(field_cfg, "model", None) or EMBED_MODEL,
                "namespace": namespace,
                "index_name": index_name,
            }

    legacy_embed = getattr(desc, "embed", None)
    if legacy_embed is not None:
        field_map = getattr(legacy_embed, "field_map", None) or {}
        return {
            "api_mode": "records",
            "is_document_index": False,
            "embed_field": field_map.get("text", "chunk_text"),
            "embed_model": getattr(legacy_embed, "model", None) or EMBED_MODEL,
            "namespace": namespace,
            "index_name": index_name,
        }

    return {
        "api_mode": "vectors",
        "is_document_index": False,
        "embed_field": "text",
        "embed_model": EMBED_MODEL,
        "namespace": "",
        "index_name": index_name,
    }


def list_ollama_models(base_url: str = OLLAMA_BASE_URL, timeout: float = 2.5) -> List[str]:
    """Return locally installed Ollama model tags, or [] if Ollama is unreachable."""
    url = f"{base_url.rstrip('/')}/api/tags"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
    except Exception:
        return []


def initialize_rag_clients(
    pinecone_key: str,
    groq_key: Optional[str] = None,
    index_name: str = DEFAULT_INDEX_NAME,
    require_groq: bool = False,
):
    """
    Initialize and validate Pinecone index and (optionally) Groq client.

    Returns (pc_client, pinecone_index, groq_client_or_none, vector_count).
    Raises RagConfigurationError with actionable instructions on failure.
    """
    try:
        from pinecone import Pinecone
    except ImportError as exc:
        raise RagConfigurationError(
            "The 'pinecone' package is not installed. Run: pip install pinecone"
        ) from exc

    if not pinecone_key:
        raise RagConfigurationError("PINECONE_API_KEY is missing.")

    groq_client = None
    if groq_key:
        try:
            from groq import Groq
        except ImportError as exc:
            raise RagConfigurationError(
                "The 'groq' package is not installed. Run: pip install groq"
            ) from exc
        groq_client = Groq(api_key=groq_key)
    elif require_groq:
        raise RagConfigurationError("GROQ_API_KEY is missing.")

    pc = Pinecone(api_key=pinecone_key)
    existing_indexes = [idx["name"] for idx in pc.list_indexes()]
    if index_name not in existing_indexes:
        raise RagConfigurationError(
            f"Pinecone index '{index_name}' was not found (available: {existing_indexes}). "
            "Run 'python ingest_to_pinecone.py' or sync the knowledge base first."
        )

    index = pc.Index(index_name)
    stats = index.describe_index_stats()
    vector_count = int(stats.get("total_vector_count", 0))
    return pc, index, groq_client, vector_count


def format_field_context(
    growth_summary: Optional[Dict] = None,
    health_summary: Optional[Dict] = None,
    weeds_summary: Optional[Dict] = None,
) -> str:
    """Format available drone image analysis summaries into structured prompt context."""
    parts = []
    if growth_summary:
        stage_counts = growth_summary.get("stage_counts", {})
        counts_text = ", ".join(f"{k}: {v}" for k, v in stage_counts.items())
        parts.append(
            f"- Growth Stage Analysis: Majority stage is '{growth_summary.get('majority_stage', 'Unknown')}' "
            f"across {growth_summary.get('region_count', 0)} regions ({counts_text})."
        )

    if health_summary:
        parts.append(
            f"- Field Health Analysis: Healthy {health_summary.get('healthy_pct', 0.0):.1f}%, "
            f"At-Risk {health_summary.get('at_risk_pct', 0.0):.1f}%, "
            f"Unhealthy {health_summary.get('unhealthy_pct', 0.0):.1f}% "
            f"(Mean unhealthy score: {health_summary.get('severity_index', 0.0):.1f}% across "
            f"{health_summary.get('total_patches', 0)} patches). "
            f"System status: {health_summary.get('action_level', 'N/A')}"
        )

    if weeds_summary:
        parts.append(
            f"- Foreground / Weed Mask Analysis: Detected foreground coverage is "
            f"{weeds_summary.get('foreground_pct', 0.0):.2f}% "
            f"(binary foreground mask; does not classify weed species)."
        )

    return "\n".join(parts)


def build_retrieval_query(
    query: str,
    growth_summary: Optional[Dict] = None,
    health_summary: Optional[Dict] = None,
    weeds_summary: Optional[Dict] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """
    Build an effective semantic search query for Pinecone.

    Enriches short follow-up questions with recent user topic and enriches
    field-referential questions with detected growth stage / health / weed terms.
    """
    cleaned = query.strip()
    lowered = cleaned.lower()

    hints: List[str] = []

    # Carry forward recent user topic on short or referential follow-ups
    follow_up_cues = ("it", "this", "that", "they", "dosage", "dose", "spray", "how much", "when")
    if chat_history and (len(cleaned.split()) <= 6 or any(cue in lowered for cue in follow_up_cues)):
        recent_user_turns = [m["content"] for m in chat_history if m.get("role") == "user"]
        if recent_user_turns:
            hints.append(recent_user_turns[-1])

    # Add field analysis hints when user refers to their analyzed field/image
    field_cues = ("my field", "my crop", "this field", "this image", "result", "analysis", "report", "stage", "what should i do")
    if any(cue in lowered for cue in field_cues):
        if growth_summary and growth_summary.get("majority_stage"):
            hints.append(f"rice {growth_summary['majority_stage']} stage management")
        if health_summary and health_summary.get("unhealthy_pct", 0) >= 15:
            hints.append("rice disease symptoms management")
        if weeds_summary and weeds_summary.get("foreground_pct", 0) >= 5:
            hints.append("weedy rice weed control")

    if not hints:
        return cleaned
    return f"{cleaned} | Context: {' ; '.join(hints)}"


def _format_retrieved_matches(items: List[Dict]) -> Tuple[str, List[Dict]]:
    """Format normalized match dicts into LLM context text and source metadata."""
    if not items:
        return "", []

    context_blocks: List[str] = []
    sources: List[Dict] = []
    for i, item in enumerate(items, 1):
        score = float(item.get("score", 0.0) or 0.0)
        title = item.get("title", "Unknown")
        section = item.get("section", "General")
        source = item.get("source", "")
        text = item.get("text", "")

        context_blocks.append(
            f"--- Context Block [{i}] (Relevance Score: {score:.3f}) ---\n{text}\n"
        )
        sources.append({
            "title": title,
            "section": section,
            "source": source,
            "score": score,
            "text": text,
        })
    return "\n".join(context_blocks), sources


def _retrieve_via_documents(index, query: str, top_k: int, embed_field: str, namespace: str) -> Tuple[str, List[Dict]]:
    from pinecone import EmbedQuery

    search_response = index.documents.search(
        namespace=namespace,
        top_k=top_k,
        score_by=[EmbedQuery(field=embed_field, query=query)],
        include_fields=["title", embed_field, "category", "causal_agent", "section", "source"],
    )
    matches = getattr(search_response, "matches", []) or []
    items = [
        {
            "score": getattr(doc, "score", 0.0) or 0.0,
            "title": doc.get("title", "Unknown"),
            "section": doc.get("section", "General"),
            "source": doc.get("source", ""),
            "text": doc.get(embed_field, "") or doc.get("text", ""),
        }
        for doc in matches
    ]
    return _format_retrieved_matches(items)


def _retrieve_via_records(index, query: str, top_k: int, embed_field: str, namespace: str) -> Tuple[str, List[Dict]]:
    search_response = index.search(
        namespace=namespace,
        top_k=top_k,
        inputs={"text": query},
        fields=["title", embed_field, "category", "causal_agent", "section", "source"],
    )
    result = getattr(search_response, "result", None)
    hits = getattr(result, "hits", []) if result is not None else []
    items = []
    for hit in hits:
        fields = getattr(hit, "fields", None) or {}
        score = getattr(hit, "score", None)
        if score is None:
            score = getattr(hit, "_score", 0.0)
        items.append({
            "score": score or 0.0,
            "title": fields.get("title", "Unknown"),
            "section": fields.get("section", "General"),
            "source": fields.get("source", ""),
            "text": fields.get(embed_field, "") or fields.get("text", ""),
        })
    return _format_retrieved_matches(items)


def _retrieve_via_vectors(pc, index, query: str, top_k: int, embed_model: str) -> Tuple[str, List[Dict]]:
    embed_response = pc.inference.embed(
        model=embed_model,
        inputs=[query],
        parameters={"input_type": "query"},
    )
    query_vector = embed_response[0]["values"]

    search_results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True,
    )
    matches = search_results.get("matches", [])
    items = [
        {
            "score": match.get("score", 0.0),
            "title": match.get("metadata", {}).get("title", "Unknown"),
            "section": match.get("metadata", {}).get("section", "General"),
            "source": match.get("metadata", {}).get("source", ""),
            "text": match.get("metadata", {}).get("text", ""),
        }
        for match in matches
    ]
    return _format_retrieved_matches(items)


def retrieve_context(
    pc,
    index,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    embed_model: str = EMBED_MODEL,
    index_config: Optional[Dict] = None,
) -> Tuple[str, List[Dict]]:
    """Search Pinecone (Documents API, Records API, or Vectors API) and return context + sources."""
    cfg = index_config or {}
    api_mode = cfg.get("api_mode") or ("documents" if cfg.get("is_document_index") else "vectors")
    embed_field = cfg.get("embed_field", "chunk_text")
    namespace = cfg.get("namespace", DEFAULT_NAMESPACE) or DEFAULT_NAMESPACE

    if api_mode == "documents":
        try:
            return _retrieve_via_documents(index, query, top_k, embed_field, namespace)
        except Exception as exc:
            if "not served by the documents api" not in str(exc).lower():
                raise
            # Refresh mode cleanly if cached config is stale or index was recreated
            refreshed = detect_index_config(pc, index_name=cfg.get("index_name", DEFAULT_INDEX_NAME))
            api_mode = refreshed.get("api_mode", "vectors")
            embed_field = refreshed.get("embed_field", "chunk_text")
            namespace = refreshed.get("namespace", DEFAULT_NAMESPACE) or DEFAULT_NAMESPACE

    if api_mode == "records":
        return _retrieve_via_records(index, query, top_k, embed_field, namespace)

    return _retrieve_via_vectors(pc, index, query, top_k, embed_model)


def build_llm_messages(
    query: str,
    context: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    field_context: str = "",
    language: str = "en",
    max_history_messages: int = 4,
) -> List[Dict[str, str]]:
    """Construct a token-conscious chat payload with system rules, recent turns, and retrieved context."""
    lang_name = SUPPORTED_LANGUAGES.get(language, "English")
    system_content = SYSTEM_PROMPT
    if lang_name != "English":
        system_content += (
            f"\n9. Respond completely in natural {lang_name} (Devanagari script). Keep chemical names, product formulations, "
            "and measurement units (e.g., g/L, ml/L, kg/ha, L/acre) accurate and easy to read."
        )

    messages: List[Dict[str, str]] = [{"role": "system", "content": system_content}]

    if chat_history:
        for turn in chat_history[-max_history_messages:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in ("user", "assistant") and content:
                if role == "assistant" and len(content) > MAX_HISTORY_ASSISTANT_CHARS:
                    content = content[:MAX_HISTORY_ASSISTANT_CHARS].rstrip() + "..."
                messages.append({"role": role, "content": content})

    trimmed_context = context.strip()
    if len(trimmed_context) > MAX_CONTEXT_CHARS:
        trimmed_context = trimmed_context[:MAX_CONTEXT_CHARS].rsplit("\n", 1)[0] + "\n... [context trimmed]"

    field_section = ""
    if field_context.strip():
        field_section = (
            "Drone Field Analysis Context (Current Session):\n"
            "--------------------------------------------------\n"
            f"{field_context.strip()}\n"
            "--------------------------------------------------\n\n"
        )

    user_message = (
        f"{field_section}"
        "Retrieved Knowledge Context:\n"
        "==================================================\n"
        f"{trimmed_context}\n"
        "==================================================\n\n"
        f"Farmer's Question: {query}\n\n"
        "Please provide your grounded advisory response:"
    )
    messages.append({"role": "user", "content": user_message})
    return messages


def _extract_retry_seconds(error: Exception) -> Optional[float]:
    """Parse Groq's 'Please try again in X.Xs' message when present."""
    match = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)s", str(error), re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None


def _is_rate_limit_error(error: Exception) -> bool:
    msg = str(error).lower()
    return "429" in msg or "rate_limit_exceeded" in msg or "rate limit" in msg


def _strip_think_tags(text: str) -> str:
    """Remove stray <think>...</think> blocks if an Ollama model emits them."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def translate_query_to_english(
    query: str,
    ollama_model: Optional[str] = DEFAULT_OLLAMA_MODEL,
    groq_client=None,
    groq_model: str = "qwen/qwen3.8-27b",
    ollama_base_url: str = OLLAMA_BASE_URL,
) -> str:
    """
    If query contains Devanagari text (Hindi/Marathi), translate it to concise
    English keywords/question for better dense retrieval against English KB chunks.
    Falls back cleanly to original query on any error.
    """
    if not re.search(r"[\u0900-\u097f]", query):
        return query

    prompt_msgs = [
        {
            "role": "system",
            "content": (
                "Translate the farmer's Hindi or Marathi paddy-rice question into clear English "
                "for search. Output ONLY the English translation, nothing else."
            ),
        },
        {"role": "user", "content": query},
    ]

    # Prefer fast non-thinking Ollama models (avoid slow Thinking-2507 / huge models for query translation)
    if ollama_model and "4b" not in ollama_model.lower() and "7b" not in ollama_model.lower():
        try:
            payload = {
                "model": ollama_model,
                "messages": prompt_msgs,
                "stream": False,
                "options": {"temperature": 0.0, "num_ctx": 1024, "num_predict": 120},
            }
            if "qwen3" in ollama_model.lower():
                payload["think"] = False
            req = urllib.request.Request(
                f"{ollama_base_url.rstrip('/')}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            translated = _strip_think_tags(data.get("message", {}).get("content", ""))
            if translated:
                return translated
        except Exception:
            pass

    if groq_client is not None:
        for candidate in ("qwen/qwen3.8-27b", groq_model):
            try:
                resp = groq_client.chat.completions.create(
                    model=candidate,
                    messages=prompt_msgs,
                    temperature=0.0,
                    max_tokens=200,
                )
                translated = (resp.choices[0].message.content or "").strip()
                if translated:
                    return translated
            except Exception:
                continue

    return query


def _open_ollama_stream(
    messages: List[Dict[str, str]],
    ollama_model: str,
    temperature: float,
    max_tokens: int,
    base_url: str = OLLAMA_BASE_URL,
    num_ctx: int = OLLAMA_NUM_CTX,
    timeout: float = OLLAMA_TIMEOUT_SECONDS,
) -> Generator[str, None, None]:
    """
    Open a streaming Ollama /api/chat call and verify the first token arrives
    before returning a token generator so failures trigger clean Groq fallback.
    """
    payload: Dict = {
        "model": ollama_model,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
            "num_predict": max_tokens,
            "repeat_penalty": 1.15,
            "repeat_last_n": 64,
        },
    }
    if "qwen3" in ollama_model.lower():
        payload["think"] = False

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    deadline = time.time() + timeout
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Ollama HTTP {exc.code}: {body or exc.reason}") from exc

    def _iter_tokens() -> Generator[str, None, None]:
        in_think = False
        try:
            for raw_line in resp:
                if time.time() > deadline:
                    break
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                chunk = json.loads(line)
                if chunk.get("error"):
                    raise RuntimeError(f"Ollama error: {chunk['error']}")
                token = chunk.get("message", {}).get("content", "")
                if token:
                    if "<think>" in token:
                        in_think = True
                        token = token.split("<think>", 1)[0]
                    if in_think:
                        if "</think>" in token:
                            in_think = False
                            token = token.split("</think>", 1)[1]
                        else:
                            token = ""
                    if token:
                        yield token
                if chunk.get("done"):
                    break
        finally:
            resp.close()

    gen = _iter_tokens()
    first_token = ""
    for tok in gen:
        if tok:
            first_token = tok
            break

    if not first_token:
        raise RuntimeError(f"Ollama model '{ollama_model}' returned an empty response.")

    def _chained() -> Generator[str, None, None]:
        yield first_token
        yield from gen

    return _chained()


def stream_rag_answer(
    groq_client,
    query: str,
    context: str,
    model: str = DEFAULT_GROQ_MODEL,
    chat_history: Optional[List[Dict[str, str]]] = None,
    field_context: str = "",
    language: str = "en",
    temperature: float = 0.2,
    max_tokens: int = 1000,
    use_ollama_primary: bool = True,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_base_url: str = OLLAMA_BASE_URL,
    ollama_num_ctx: int = OLLAMA_NUM_CTX,
    ollama_timeout: float = OLLAMA_TIMEOUT_SECONDS,
    response_meta: Optional[Dict] = None,
) -> Generator[str, None, None]:
    """
    Stream grounded advisory response tokens.

    Provider order:
    1. Local Ollama model (default when use_ollama_primary=True)
    2. Groq cloud fallback across `model` + AVAILABLE_GROQ_MODELS on any Ollama failure
       or Groq 429 TPM rate limit.

    Populates `response_meta` (when provided) with `provider`, `model`,
    `fallback_used`, and `fallback_reason` so UI/CLI can show which model answered.
    """
    messages = build_llm_messages(
        query=query,
        context=context,
        chat_history=chat_history,
        field_context=field_context,
        language=language,
    )

    fallback_reason = ""
    if use_ollama_primary and ollama_model:
        try:
            ollama_stream = _open_ollama_stream(
                messages=messages,
                ollama_model=ollama_model,
                temperature=temperature,
                max_tokens=max_tokens,
                base_url=ollama_base_url,
                num_ctx=ollama_num_ctx,
                timeout=ollama_timeout,
            )
            if response_meta is not None:
                response_meta.update({
                    "provider": "Ollama (Local)",
                    "model": ollama_model,
                    "fallback_used": False,
                    "fallback_reason": "",
                })
            for tok in ollama_stream:
                yield tok
            return
        except Exception as exc:
            fallback_reason = f"Ollama '{ollama_model}' failed ({exc})"
            if groq_client is None:
                raise RagConfigurationError(
                    f"{fallback_reason} and no GROQ_API_KEY is configured for fallback."
                ) from exc

    if groq_client is None:
        raise RagConfigurationError("GROQ_API_KEY is missing and Ollama primary is disabled.")

    candidate_models = [model] + [m for m in AVAILABLE_GROQ_MODELS if m != model]
    response_stream = None
    active_groq_model = model
    last_rate_limit_error: Optional[Exception] = None

    for candidate in candidate_models:
        try:
            response_stream = groq_client.chat.completions.create(
                model=candidate,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            active_groq_model = candidate
            break
        except Exception as exc:
            if _is_rate_limit_error(exc):
                last_rate_limit_error = exc
                continue
            if "model_not_found" in str(exc) or "404" in str(exc):
                continue
            raise

    if response_stream is None and last_rate_limit_error is not None:
        wait_seconds = _extract_retry_seconds(last_rate_limit_error)
        if wait_seconds is not None and wait_seconds <= 15.0:
            time.sleep(min(wait_seconds + 0.5, 15.5))
            try:
                response_stream = groq_client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                )
                active_groq_model = model
            except Exception as retry_exc:
                if _is_rate_limit_error(retry_exc):
                    last_rate_limit_error = retry_exc
                else:
                    raise

        if response_stream is None:
            retry_hint = (
                f" Please wait ~{wait_seconds:.0f} seconds and try again."
                if wait_seconds is not None
                else " Please wait a few seconds and try again."
            )
            raise RagRateLimitError(
                f"Groq token-per-minute rate limit reached.{retry_hint}"
            ) from last_rate_limit_error

    if response_stream is None:
        raise RagConfigurationError(f"No configured Groq model was reachable (tried: {candidate_models}).")

    groq_fallback = bool(fallback_reason) or (active_groq_model != model)
    if active_groq_model != model and not fallback_reason:
        fallback_reason = f"Primary Groq model '{model}' hit rate limit"

    if response_meta is not None:
        response_meta.update({
            "provider": "Groq (Fallback)" if groq_fallback else "Groq (Cloud)",
            "model": active_groq_model,
            "fallback_used": groq_fallback,
            "fallback_reason": fallback_reason,
        })

    for chunk in response_stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            yield delta


def generate_rag_answer(
    groq_client,
    query: str,
    context: str,
    model: str = DEFAULT_GROQ_MODEL,
    chat_history: Optional[List[Dict[str, str]]] = None,
    field_context: str = "",
    language: str = "en",
    temperature: float = 0.2,
    max_tokens: int = 1000,
    use_ollama_primary: bool = True,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_base_url: str = OLLAMA_BASE_URL,
    ollama_num_ctx: int = OLLAMA_NUM_CTX,
    ollama_timeout: float = OLLAMA_TIMEOUT_SECONDS,
    response_meta: Optional[Dict] = None,
) -> str:
    """Collect a complete grounded advisory response (Ollama primary with Groq fallback)."""
    return "".join(
        stream_rag_answer(
            groq_client=groq_client,
            query=query,
            context=context,
            model=model,
            chat_history=chat_history,
            field_context=field_context,
            language=language,
            temperature=temperature,
            max_tokens=max_tokens,
            use_ollama_primary=use_ollama_primary,
            ollama_model=ollama_model,
            ollama_base_url=ollama_base_url,
            ollama_num_ctx=ollama_num_ctx,
            ollama_timeout=ollama_timeout,
            response_meta=response_meta,
        )
    )


def build_suggested_questions(
    growth_summary: Optional[Dict] = None,
    health_summary: Optional[Dict] = None,
    weeds_summary: Optional[Dict] = None,
) -> List[str]:
    """Generate context-aware quick-ask prompts based on current field analyses."""
    suggestions: List[str] = []

    if growth_summary and growth_summary.get("majority_stage"):
        stage = growth_summary["majority_stage"]
        suggestions.append(
            f"My field's majority growth stage is {stage}. What water depth, nutrients, and diseases should I watch right now?"
        )

    if health_summary:
        unhealthy = health_summary.get("unhealthy_pct", 0.0)
        at_risk = health_summary.get("at_risk_pct", 0.0)
        if unhealthy >= 15 or at_risk >= 25:
            suggestions.append(
                f"My field shows {unhealthy:.1f}% unhealthy and {at_risk:.1f}% at-risk patches. How should I scout for rice diseases and calibrate sprayer water volume?"
            )

    if weeds_summary and weeds_summary.get("foreground_pct", 0.0) >= 5.0:
        suggestions.append(
            "How can I distinguish and manage weedy rice in my paddy field using integrated weed management?"
        )

    defaults = [
        "What fungicide and spray water volume should I use for Rice Blast and Brown Spot?",
        "How do I estimate paddy yield before harvest and what grain moisture is safe for storage?",
        "When should I apply nitrogen top-dressing using a Leaf Colour Chart?",
        "What are the symptoms and vector control options for Rice Tungro disease?",
    ]
    for q in defaults:
        if q not in suggestions:
            suggestions.append(q)

    return suggestions[:4]
