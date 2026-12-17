from io import BytesIO

import numpy as np
import streamlit as st
from PIL import Image

from ingest_to_pinecone import INDEX_NAME as DEFAULT_KB_INDEX, ingest_to_pinecone, load_all_markdown_chunks
from prog_utils.growth import analyze_growth_image, load_growth_model
from prog_utils.objects import analyze_object_image, load_objects_model
from prog_utils.rag_bot import (
	AVAILABLE_GROQ_MODELS,
	DEFAULT_GROQ_MODEL,
	DEFAULT_INDEX_NAME,
	DEFAULT_OLLAMA_MODEL,
	DEFAULT_TOP_K,
	RECOMMENDED_OLLAMA_MODELS,
	SUPPORTED_LANGUAGES,
	RagConfigurationError,
	RagRateLimitError,
	build_retrieval_query,
	build_suggested_questions,
	detect_index_config,
	format_field_context,
	initialize_rag_clients,
	list_ollama_models,
	resolve_api_keys,
	retrieve_context,
	stream_rag_answer,
	translate_query_to_english,
)
from prog_utils.regions import analyze_rgb_image, load_model


PROJECT_NAME = "AI-Enabled Drone-Based Crop Health Monitoring and Advisory System for Precision Agriculture"
PAGES = [
	"01 · Upload",
	"02 · Growth stage",
	"03 · Healthy & unhealthy regions",
	"04 · Weeds",
	"05 · Dhan Saathi Advisory",
]
FILE_TYPES = ["png", "jpg", "jpeg", "tif", "tiff"]

st.set_page_config(page_title=PROJECT_NAME, page_icon="🌾", layout="wide")
st.markdown(
	"""
	<style>
		:root {
			--field-green: #245c43;
			--leaf-green: #719b62;
			--sun-yellow: #e6b84a;
			--soil-ink: #20352b;
			--paper: #f5f7f1;
		}
		.stApp { background: var(--paper); color: var(--soil-ink); }
		[data-testid="stHeader"] { background: transparent; }
		[data-testid="stSidebar"] { background: #e9efe5; border-right: 1px solid #d6e0d2; }
		.project-title {
			max-width: 1100px;
			margin: 0.35rem 0 0.6rem;
			color: var(--field-green);
			font-family: Georgia, 'Times New Roman', serif;
			font-size: clamp(1.8rem, 3.4vw, 3.1rem);
			font-weight: 700;
			line-height: 1.08;
		}
		.page-kicker {
			color: #607367;
			font-size: 0.78rem;
			font-weight: 700;
			text-transform: uppercase;
		}
		.stButton > button[kind="primary"] {
			background: var(--field-green);
			border-color: var(--field-green);
		}
		.stButton > button[kind="primary"]:hover {
			background: #174832;
			border-color: #174832;
		}
		[data-testid="stMetric"] {
			background: #fff;
			border: 1px solid #dce5d9;
			border-radius: 6px;
			padding: 0.8rem 1rem;
		}
		[data-testid="stProgressBar"] > div > div { background: var(--leaf-green); }
		@media (max-width: 700px) {
			.project-title { font-size: 1.8rem; }
		}
	</style>
	""",
	unsafe_allow_html=True,
)

if "workflow_page" not in st.session_state:
	st.session_state.workflow_page = PAGES[0]
if "upload_widget_version" not in st.session_state:
	st.session_state.upload_widget_version = 0

st.markdown(f"<div class='project-title'>{PROJECT_NAME}</div>", unsafe_allow_html=True)
st.caption("Precision agriculture · Field image analysis and decision support")

with st.sidebar:
	st.markdown("### Field workflow")
	selected_page = st.radio(
		"Analysis steps",
		PAGES,
		key="workflow_page",
		label_visibility="collapsed",
	)
	st.progress((PAGES.index(selected_page) + 1) / len(PAGES))
	st.caption(f"Step {PAGES.index(selected_page) + 1} of {len(PAGES)}")
	st.divider()
	st.caption("RGB imagery is used for all analyses. Growth-stage analysis requires 1280 × 960 pixels.")


def read_image(image_bytes, mode="RGB"):
	with Image.open(BytesIO(image_bytes)) as image:
		return image.convert(mode)


def clear_analysis_results():
	for key in ("growth_result", "health_result", "weeds_result"):
		st.session_state.pop(key, None)


def open_advisory_with_prompt(prompt_text):
	st.session_state.pending_rag_prompt = prompt_text
	st.session_state.workflow_page = PAGES[4]


def get_secret_or_env_keys():
	env_pc, env_groq = resolve_api_keys(
		st.session_state.get("user_pinecone_key"),
		st.session_state.get("user_groq_key"),
	)
	if not env_pc or not env_groq:
		try:
			if not env_pc:
				env_pc = str(st.secrets.get("PINECONE_API_KEY", "")).strip()
			if not env_groq:
				env_groq = str(st.secrets.get("GROQ_API_KEY", "")).strip()
		except Exception:
			pass
	return env_pc, env_groq


@st.cache_resource
def get_cached_rag_clients(pinecone_key, groq_key, index_name, require_groq):
	pc, index, groq_client, vector_count = initialize_rag_clients(
		pinecone_key, groq_key, index_name=index_name, require_groq=require_groq
	)
	index_config = detect_index_config(pc, index_name=index_name)
	return pc, index, groq_client, vector_count, index_config


def render_upload_page():
	st.markdown("<div class='page-kicker'>Start here</div>", unsafe_allow_html=True)
	st.header("Upload field imagery")
	st.write("Add the drone's RGB field image. NIR and red-band imagery can also be attached for future multispectral analysis.")

	version = st.session_state.upload_widget_version
	rgb_upload = st.file_uploader("RGB image · required", type=FILE_TYPES, key=f"rgb_{version}")
	optional_columns = st.columns(2)
	with optional_columns[0]:
		nir_upload = st.file_uploader("NIR image · optional", type=FILE_TYPES, key=f"nir_{version}")
	with optional_columns[1]:
		red_upload = st.file_uploader("R-band image · optional", type=FILE_TYPES, key=f"red_{version}")

	for key, upload in (("rgb_bytes", rgb_upload), ("nir_bytes", nir_upload), ("red_bytes", red_upload)):
		if upload is not None:
			new_bytes = upload.getvalue()
			if st.session_state.get(key) != new_bytes:
				st.session_state[key] = new_bytes
				clear_analysis_results()

	if st.button("Clear uploaded images", disabled=not st.session_state.get("rgb_bytes")):
		for key in ("rgb_bytes", "nir_bytes", "red_bytes"):
			st.session_state.pop(key, None)
		clear_analysis_results()
		st.session_state.upload_widget_version += 1
		st.rerun()

	rgb_bytes = st.session_state.get("rgb_bytes")
	if not rgb_bytes:
		st.info("Upload an RGB image to unlock the analysis pages.")
		return

	try:
		preview_items = [("RGB field image", read_image(rgb_bytes))]
		if st.session_state.get("nir_bytes"):
			preview_items.append(("NIR", read_image(st.session_state.nir_bytes, "L")))
		if st.session_state.get("red_bytes"):
			preview_items.append(("R band", read_image(st.session_state.red_bytes, "L")))
		st.success(f"RGB image ready · {preview_items[0][1].width} × {preview_items[0][1].height} pixels")
		columns = st.columns(len(preview_items))
		for column, (label, image) in zip(columns, preview_items):
			column.image(image, caption=label, width="stretch")
		if len(preview_items) > 1:
			st.info("Multispectral analysis is under development; optional images are stored for this session.")
	except Exception as error:
		st.error(f"Could not open the uploaded image: {error}")


def render_growth_page():
	st.markdown("<div class='page-kicker'>Crop development</div>", unsafe_allow_html=True)
	st.header("Growth stage")
	st.write("Classify the crop stage across 12 non-overlapping field regions.")
	rgb_bytes = st.session_state.get("rgb_bytes")
	if not rgb_bytes:
		st.warning("Upload an RGB image on the Upload page to continue.")
		return
	try:
		rgb_image = read_image(rgb_bytes)
		if rgb_image.size != (1280, 960):
			st.warning("Growth-stage analysis requires an image that is exactly 1280 × 960 pixels.")
			st.caption(f"Current image: {rgb_image.width} × {rgb_image.height} pixels")
			return
		if st.button("Analyze growth stage", type="primary"):
			with st.spinner("Loading growth-stage model and analyzing regions..."):
				model, device = load_growth_model()
				overlay, results, summary = analyze_growth_image(rgb_image, model, device)
			st.session_state.growth_result = (overlay, results, summary)
		if "growth_result" in st.session_state:
			overlay, results, summary = st.session_state.growth_result
			st.image(overlay, caption="Growth-stage regions", width="stretch")
			metric_columns = st.columns(2)
			metric_columns[0].metric("Most common stage", summary["majority_stage"])
			metric_columns[1].metric("Regions analyzed", summary["region_count"])
			st.write("Stage counts", summary["stage_counts"])
			st.dataframe(results, width="stretch", hide_index=True)
			st.button(
				f"🌾 Ask Dhan Saathi about {summary['majority_stage']} stage",
				on_click=open_advisory_with_prompt,
				args=(
					f"My field's majority growth stage is {summary['majority_stage']}. "
					"What water management, nutrient care, and disease watch should I follow now?",
				),
			)
	except Exception as error:
		st.error(f"Could not analyze the growth stage: {error}")


def render_health_page():
	st.markdown("<div class='page-kicker'>Plant condition</div>", unsafe_allow_html=True)
	st.header("Healthy and unhealthy regions")
	st.write("Score overlapping image patches and review the field-level health map and advisory.")
	rgb_bytes = st.session_state.get("rgb_bytes")
	if not rgb_bytes:
		st.warning("Upload an RGB image on the Upload page to continue.")
		return
	try:
		rgb_image = read_image(rgb_bytes)
		if st.button("Analyze field health", type="primary"):
			with st.spinner("Loading health model and analyzing image patches..."):
				model = load_model()
				overlay, patch_results, summary = analyze_rgb_image(np.asarray(rgb_image), model)
			st.session_state.health_result = (overlay, patch_results, summary)
		if "health_result" in st.session_state:
			overlay, patch_results, summary = st.session_state.health_result
			st.image(overlay, caption="RGB health map", width="stretch")
			metric_columns = st.columns(4)
			metric_columns[0].metric("Healthy", f"{summary['healthy_pct']:.1f}%")
			metric_columns[1].metric("At risk", f"{summary['at_risk_pct']:.1f}%")
			metric_columns[2].metric("Unhealthy", f"{summary['unhealthy_pct']:.1f}%")
			metric_columns[3].metric("Mean unhealthy score", f"{summary['severity_index']:.1f}%")
			st.info(summary["action_level"])
			st.caption(f"{summary['total_patches']} patches analyzed")
			st.subheader("Patch results")
			st.dataframe(patch_results, width="stretch", hide_index=True)
			st.download_button(
				"Download patch report (CSV)",
				patch_results.to_csv(index=False).encode("utf-8"),
				file_name="patch_evaluation_report.csv",
				mime="text/csv",
			)
			st.button(
				"🌾 Ask Dhan Saathi about this health report",
				on_click=open_advisory_with_prompt,
				args=(
					f"My field health scan shows {summary['healthy_pct']:.1f}% healthy, "
					f"{summary['at_risk_pct']:.1f}% at-risk, and {summary['unhealthy_pct']:.1f}% unhealthy patches "
					f"(severity index {summary['severity_index']:.1f}%). What scouting steps and disease management should I take?",
				),
			)
	except Exception as error:
		st.error(f"Could not analyze field health: {error}")


def render_weeds_page():
	st.markdown("<div class='page-kicker'>Foreground mapping</div>", unsafe_allow_html=True)
	st.header("Weed and foreground mask")
	st.write("Generate a binary foreground mask and inspect the highlighted regions against the original image.")
	st.info("The current U-Net produces a binary mask; it does not identify separate weed or object categories.")
	rgb_bytes = st.session_state.get("rgb_bytes")
	if not rgb_bytes:
		st.warning("Upload an RGB image on the Upload page to continue.")
		return
	try:
		rgb_image = read_image(rgb_bytes)
		if st.button("Analyze weeds", type="primary"):
			with st.spinner("Loading U-Net and generating the foreground mask..."):
				model = load_objects_model()
				mask, overlay, summary = analyze_object_image(rgb_image, model)
			st.session_state.weeds_result = (mask, overlay, summary)
		if "weeds_result" in st.session_state:
			mask, overlay, summary = st.session_state.weeds_result
			image_columns = st.columns(2)
			image_columns[0].image(mask, caption="Predicted foreground mask", width="stretch")
			image_columns[1].image(overlay, caption="Foreground overlay", width="stretch")
			st.metric("Detected foreground", f"{summary['foreground_pct']:.2f}%")
			st.button(
				"🌾 Ask Dhan Saathi about weed & crop management",
				on_click=open_advisory_with_prompt,
				args=(
					f"The foreground mask shows {summary['foreground_pct']:.2f}% coverage. "
					"How do I identify weedy rice and manage weeds safely in my paddy field?",
				),
			)
	except Exception as error:
		st.error(f"Could not analyze weeds: {error}")


def render_advisory_page():
	st.markdown("<div class='page-kicker'>Precision advisory</div>", unsafe_allow_html=True)
	st.header("Dhan Saathi · Rice Crop RAG Advisor")
	st.write(
		"Ask questions grounded in the 22 curated ICAR-NRRI disease guides, "
		"DWR weedy rice monographs, and IRRI/TNAU growth-stage & yield advisories."
	)

	if "rag_messages" not in st.session_state:
		st.session_state.rag_messages = []

	growth_summary = st.session_state["growth_result"][2] if "growth_result" in st.session_state else None
	health_summary = st.session_state["health_result"][2] if "health_result" in st.session_state else None
	weeds_summary = st.session_state["weeds_result"][2] if "weeds_result" in st.session_state else None
	has_field_context = any([growth_summary, health_summary, weeds_summary])

	pc_key, groq_key = get_secret_or_env_keys()
	installed_ollama = list_ollama_models()
	ollama_options = list(installed_ollama)
	for rec_model in RECOMMENDED_OLLAMA_MODELS:
		if rec_model not in ollama_options:
			ollama_options.append(rec_model)
	if DEFAULT_OLLAMA_MODEL not in ollama_options:
		ollama_options.insert(0, DEFAULT_OLLAMA_MODEL)

	keys_ready = bool(pc_key and (groq_key or installed_ollama))

	model_options = list(AVAILABLE_GROQ_MODELS)
	if DEFAULT_GROQ_MODEL not in model_options:
		model_options.insert(0, DEFAULT_GROQ_MODEL)

	with st.expander("⚙️ Advisory Engine & Knowledge Base Settings", expanded=not keys_ready):
		key_cols = st.columns(2)
		with key_cols[0]:
			entered_pc = st.text_input(
				"Pinecone API Key",
				value=st.session_state.get("user_pinecone_key", ""),
				type="password",
				placeholder="Loaded from .env / secrets" if pc_key else "Enter PINECONE_API_KEY",
			)
			if entered_pc:
				st.session_state.user_pinecone_key = entered_pc.strip()
		with key_cols[1]:
			entered_groq = st.text_input(
				"Groq API Key (Fallback / Cloud)",
				value=st.session_state.get("user_groq_key", ""),
				type="password",
				placeholder="Loaded from .env / secrets" if groq_key else "Enter GROQ_API_KEY",
			)
			if entered_groq:
				st.session_state.user_groq_key = entered_groq.strip()

		pc_key, groq_key = get_secret_or_env_keys()

		use_ollama_primary = st.toggle(
			"Use local Ollama Qwen model as primary (Groq as automatic fallback)",
			value=True,
			help="Runs locally via Ollama first; falls back to Groq automatically if Ollama is unavailable, out of memory, or times out.",
		)

		opt_cols = st.columns(4)
		with opt_cols[0]:
			default_ollama_idx = ollama_options.index(DEFAULT_OLLAMA_MODEL) if DEFAULT_OLLAMA_MODEL in ollama_options else 0
			selected_ollama_model = st.selectbox(
				"Primary Ollama model",
				ollama_options,
				index=default_ollama_idx,
				disabled=not use_ollama_primary,
			)
		with opt_cols[1]:
			selected_model = st.selectbox("Fallback / Cloud Groq model", model_options, index=0)
		with opt_cols[2]:
			selected_lang = st.selectbox(
				"Response language",
				list(SUPPORTED_LANGUAGES.keys()),
				format_func=lambda code: SUPPORTED_LANGUAGES[code],
				index=0,
			)
		with opt_cols[3]:
			top_k = st.slider("Retrieved context blocks", min_value=2, max_value=8, value=DEFAULT_TOP_K)

		if use_ollama_primary:
			if installed_ollama:
				st.caption(f"Local Ollama detected ({len(installed_ollama)} installed: {', '.join(installed_ollama[:6])})")
			else:
				st.caption("Local Ollama server not detected on 127.0.0.1:11434 — requests will fall back to Groq.")

		keys_ready = bool(pc_key and (groq_key or (use_ollama_primary and installed_ollama)))

		index_name = st.text_input("Pinecone index name", value=DEFAULT_INDEX_NAME or DEFAULT_KB_INDEX)

		if st.button("Sync / Rebuild Pinecone Knowledge Base (22 Guides)", disabled=not pc_key):
			try:
				progress_bar = st.progress(0.0, text="Parsing curated markdown guides...")
				chunks = load_all_markdown_chunks()

				def _update_progress(done, total):
					progress_bar.progress(min(1.0, done / max(1, total)), text=f"Upserting {done}/{total} chunks to Pinecone...")

				upserted = ingest_to_pinecone(
					chunks,
					api_key=pc_key,
					index_name=index_name,
					verify=False,
					progress_callback=_update_progress,
				)
				get_cached_rag_clients.clear()
				st.success(f"Synced {upserted} knowledge chunks to Pinecone index '{index_name}'.")
			except Exception as exc:
				st.error(f"Could not sync knowledge base: {exc}")

	if has_field_context:
		include_field_context = st.toggle(
			"Include current drone field analysis in advisory",
			value=True,
			help="Passes your Growth Stage, Field Health, and Weed mask results to Dhan Saathi.",
		)
		field_context_text = (
			format_field_context(growth_summary, health_summary, weeds_summary)
			if include_field_context
			else ""
		)
		if include_field_context:
			with st.expander("🛰️ Active Drone Field Context", expanded=False):
				st.text(field_context_text)
	else:
		field_context_text = ""
		st.caption("Tip: Run analyses in Steps 02–04 to attach live field diagnostics to your questions, or ask general rice agronomy questions directly.")

	if not keys_ready:
		st.warning("Provide PINECONE_API_KEY (and either a running local Ollama instance or GROQ_API_KEY) to start Dhan Saathi.")
		return

	try:
		pc, index, groq_client, vector_count, index_config = get_cached_rag_clients(
			pc_key, groq_key, index_name, not use_ollama_primary
		)
	except RagConfigurationError as exc:
		st.error(str(exc))
		return
	except Exception as exc:
		st.error(f"Could not connect to Pinecone/Groq: {exc}")
		return

	if use_ollama_primary:
		fallback_label = f"Groq ({selected_model})" if groq_key else "No Groq fallback key"
		st.caption(f"⚡ Active RAG pipeline: **Primary:** Ollama (`{selected_ollama_model}`) → **Fallback:** {fallback_label} · **KB:** `{index_name}` ({vector_count} records)")
	else:
		st.caption(f"⚡ Active RAG pipeline: **Primary:** Groq (`{selected_model}`) · **KB:** `{index_name}` ({vector_count} records)")

	if vector_count == 0:
		st.warning(
			f"Pinecone index '{index_name}' currently has 0 vectors. "
			"Open 'Advisory Engine & Knowledge Base Settings' above and click 'Sync / Rebuild Pinecone Knowledge Base'."
		)

	suggestions = build_suggested_questions(growth_summary, health_summary, weeds_summary)
	st.markdown("**Suggested questions**")
	suggestion_cols = st.columns(2)
	for idx, suggestion in enumerate(suggestions):
		if suggestion_cols[idx % 2].button(suggestion, key=f"rag_suggest_{idx}", use_container_width=True):
			st.session_state.pending_rag_prompt = suggestion

	header_cols = st.columns([5, 1])
	with header_cols[1]:
		if st.button("Clear chat", disabled=not st.session_state.rag_messages, use_container_width=True):
			st.session_state.rag_messages = []
			st.rerun()

	for message in st.session_state.rag_messages:
		with st.chat_message(message["role"]):
			st.markdown(message["content"])
			if message["role"] == "assistant" and message.get("model_info"):
				info = message["model_info"]
				badge = f"🤖 **Answered by:** `{info.get('provider', 'LLM')}` · `{info.get('model', '')}`"
				if info.get("duration_s") is not None:
					badge += f" ({info['duration_s']:.2f}s)"
				if info.get("fallback_used") and info.get("fallback_reason"):
					badge += f" — *Fallback triggered: {info['fallback_reason']}*"
				st.caption(badge)
			if message["role"] == "assistant" and message.get("sources"):
				with st.expander("📚 Sources consulted"):
					for src in message["sources"]:
						st.markdown(
							f"- **{src['title']}** `[{src['section']}]` "
							f"(Score: `{src['score']:.3f}`) — `{src['source']}`"
						)

	user_prompt = st.chat_input("Ask Dhan Saathi in English, Hindi, or Marathi...")
	pending_prompt = st.session_state.pop("pending_rag_prompt", None)
	active_prompt = user_prompt or pending_prompt

	if active_prompt:
		history_snapshot = [
			{"role": m["role"], "content": m["content"]}
			for m in st.session_state.rag_messages
		]
		st.session_state.rag_messages.append({"role": "user", "content": active_prompt})
		with st.chat_message("user"):
			st.markdown(active_prompt)

		with st.chat_message("assistant"):
			try:
				import time as _time
				with st.spinner("Searching Dhan Saathi knowledge base..."):
					search_query = translate_query_to_english(
						active_prompt,
						ollama_model=selected_ollama_model if use_ollama_primary else None,
						groq_client=groq_client,
						groq_model=selected_model,
					)
					retrieval_query = build_retrieval_query(
						search_query,
						growth_summary=growth_summary if field_context_text else None,
						health_summary=health_summary if field_context_text else None,
						weeds_summary=weeds_summary if field_context_text else None,
						chat_history=history_snapshot,
					)
					context, sources = retrieve_context(
						pc,
						index,
						retrieval_query,
						top_k=top_k,
						index_config=index_config,
					)

				if not context:
					answer = (
						"I could not find relevant advisory passages in the knowledge base for that query. "
						"Please rephrase your question or contact your local Krishi Vigyan Kendra (KVK) or Kisan Call Centre (1800-180-1551)."
					)
					st.warning(answer)
					st.session_state.rag_messages.append({"role": "assistant", "content": answer, "sources": []})
				else:
					response_meta = {}
					t_gen = _time.time()
					answer = st.write_stream(
						stream_rag_answer(
							groq_client=groq_client,
							query=active_prompt,
							context=context,
							model=selected_model,
							chat_history=history_snapshot,
							field_context=field_context_text,
							language=selected_lang,
							use_ollama_primary=use_ollama_primary,
							ollama_model=selected_ollama_model,
							response_meta=response_meta,
						)
					)
					response_meta["duration_s"] = _time.time() - t_gen
					badge = f"🤖 **Answered by:** `{response_meta.get('provider', 'LLM')}` · `{response_meta.get('model', '')}` ({response_meta['duration_s']:.2f}s)"
					if response_meta.get("fallback_used") and response_meta.get("fallback_reason"):
						badge += f" — *Fallback triggered: {response_meta['fallback_reason']}*"
					st.caption(badge)
					if sources:
						with st.expander("📚 Sources consulted"):
							for src in sources:
								st.markdown(
									f"- **{src['title']}** `[{src['section']}]` "
									f"(Score: `{src['score']:.3f}`) — `{src['source']}`"
								)
					st.session_state.rag_messages.append({
						"role": "assistant",
						"content": answer,
						"sources": sources,
						"model_info": response_meta,
					})
			except RagRateLimitError as exc:
				st.warning(str(exc))
			except Exception as exc:
				st.error(f"Error generating advisory response: {exc}")


{
	PAGES[0]: render_upload_page,
	PAGES[1]: render_growth_page,
	PAGES[2]: render_health_page,
	PAGES[3]: render_weeds_page,
	PAGES[4]: render_advisory_page,
}[selected_page]()
