import logging
import os
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from pathlib import Path
from threading import RLock
import torch
from flask import Flask, Response, jsonify, render_template, request
from sentence_transformers import SentenceTransformer
from werkzeug.exceptions import HTTPException
from werkzeug.utils import secure_filename

from config import Config
from document_processor import chunk_blocks, extract_document
from llm_service import LLMGenerator
from retrieval import HybridRetriever
from storage import Storage
import json

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("labse-hybrid-rag")

ALLOWED_EXTENSIONS = {".pdf", ".docx"}
MODEL_LOCK = RLock()


def choose_device(configured):
    if configured == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if configured == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but unavailable; falling back to CPU.")
        return "cpu"
    return configured


def validate_file(path: Path):
    suffix = path.suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file type. Upload PDF or DOCX.")

    with path.open("rb") as handle:
        header = handle.read(8)

    if suffix == ".pdf" and not header.startswith(b"%PDF-"):
        raise ValueError("File extension is PDF but its content is not a PDF.")

    if suffix == ".docx" and not zipfile.is_zipfile(path):
        raise ValueError("File extension is DOCX but its content is not a valid DOCX.")


def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)
    app.config["MAX_CONTENT_LENGTH"] = Config.MAX_CONTENT_LENGTH

    Config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    Config.DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    Config.FAISS_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    device = choose_device(Config.DEVICE)
    logger.info("Loading LaBSE model %s on %s", Config.EMBEDDING_MODEL, device)

    model = SentenceTransformer(Config.EMBEDDING_MODEL, device=device)
    model.max_seq_length = 256

    storage = Storage(Config.DATABASE_PATH)
    retriever = HybridRetriever(
        storage=storage,
        model=model,
        index_path=Config.FAISS_INDEX_PATH,
        candidate_k=Config.CANDIDATE_K,
        rrf_k=Config.RRF_K,
    )

    llm = None
    if Config.LLM_ENABLED:
        if not Config.LLM_API_KEY:
            logger.warning("LLM_ENABLED is true, but OPENAI_API_KEY is missing.")
        else:
            llm = LLMGenerator(
                base_url=Config.LLM_BASE_URL,
                api_key=Config.LLM_API_KEY,
                model=Config.LLM_MODEL,
                fallback_models=Config.LLM_FALLBACK_MODELS,
                temperature=Config.LLM_TEMPERATURE,
                max_tokens=Config.LLM_MAX_TOKENS,
                max_input_tokens=Config.LLM_MAX_INPUT_TOKENS,
                max_context_chars=Config.LLM_MAX_CONTEXT_CHARS,
                reasoning_effort=Config.LLM_REASONING_EFFORT,
                cache_ttl_sec=Config.LLM_CACHE_TTL_SEC,
                timeout=Config.LLM_TIMEOUT,
            )
            logger.info(
                "OpenAI LLM enabled using primary model %s (fallbacks: %s)",
                Config.LLM_MODEL,
                ", ".join(Config.LLM_FALLBACK_MODELS),
            )

    app.extensions["rag_model"] = model
    app.extensions["rag_device"] = device
    app.extensions["rag_storage"] = storage
    app.extensions["rag_retriever"] = retriever
    app.extensions["rag_llm"] = llm

    def check_api_key():
        expected = Config.APP_API_KEY
        if not expected:
            return True
        supplied = request.headers.get("X-API-Key", "")
        return supplied == expected

    @app.before_request
    def protect_admin_api():
        protected_prefixes = ("/api/ingest", "/api/documents", "/api/rebuild")
        if request.path.startswith(protected_prefixes) and not check_api_key():
            return jsonify({"error": "Unauthorized"}), 401
        if request.path.startswith("/api/cms") and request.method != "GET" and not check_api_key():
            return jsonify({"error": "Unauthorized"}), 401

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify({"error": "Upload exceeds configured size limit."}), 413

    @app.errorhandler(Exception)
    def handle_unexpected(error):
        if isinstance(error, HTTPException):
            return error
        logger.exception("Unhandled application error")
        return jsonify({"error": "Internal server error."}), 500

    # --- UI Routes ---
    @app.get("/")
    def user_chatbot():
        return render_template("index.html", cms=storage.get_cms())

    @app.get("/admin")
    def admin_panel():
        return render_template("admin.html")

    # --- CMS Endpoints ---
    @app.get("/api/cms")
    def get_cms():
        return jsonify({"cms": storage.get_cms()})

    @app.post("/api/cms")
    def update_cms():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON payload."}), 400
        updated = storage.save_cms(payload)
        return jsonify({"message": "CMS updated.", "cms": updated})

    @app.post("/api/cms/reset")
    def reset_cms():
        restored = storage.reset_cms()
        return jsonify({"message": "CMS restored to defaults.", "cms": restored})

    # --- Bengali / English TTS Proxy Fallback ---
    @app.get("/api/tts")
    def tts_audio():
        text = str(request.args.get("q", "")).strip()[:200]
        lang = str(request.args.get("lang", "bn")).strip() or "bn"
        if not text:
            return jsonify({"error": "Text is required."}), 400
        url = (
            "https://translate.googleapis.com/translate_tts?ie=UTF-8&client=gtx"
            f"&tl={urllib.parse.quote(lang)}&q={urllib.parse.quote(text)}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                audio_bytes = resp.read()
            return Response(audio_bytes, mimetype="audio/mpeg")
        except Exception as exc:
            logger.warning("TTS proxy failed: %s", exc)
            return jsonify({"error": "TTS unavailable"}), 502

    @app.post("/api/transcribe")
    def transcribe_audio():
        if not Config.LLM_API_KEY:
            return jsonify({"error": "OPENAI_API_KEY is not configured."}), 503

        audio_file = request.files.get("audio")
        if not audio_file:
            return jsonify({"error": "No audio file provided."}), 400

        lang = str(request.form.get("lang", "en")).strip().lower()
        audio_bytes = audio_file.read()
        if not audio_bytes:
            return jsonify({"error": "Empty audio recording."}), 400

        filename = secure_filename(audio_file.filename or "voice.webm") or "voice.webm"
        boundary = f"----WebKitFormBoundary{uuid.uuid4().hex}"

        def field(name: str, value: str) -> bytes:
            return (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            ).encode("utf-8")

        body = (
            field("model", "gpt-4o-mini-transcribe")
            + field("language", "bn" if lang == "bn" else "en")
            + (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                f"Content-Type: {audio_file.mimetype or 'audio/webm'}\r\n\r\n"
            ).encode("utf-8")
            + audio_bytes
            + f"\r\n--{boundary}--\r\n".encode("utf-8")
        )

        req = urllib.request.Request(
            f"{Config.LLM_BASE_URL.rstrip('/')}/audio/transcriptions",
            data=body,
            headers={
                "Authorization": f"Bearer {Config.LLM_API_KEY}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return jsonify({"text": (data.get("text") or "").strip()})
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            logger.error("Transcription HTTP %s: %s", exc.code, detail)
            return jsonify({"error": "Audio transcription failed."}), 502
        except Exception as exc:
            logger.exception("Transcription error")
            return jsonify({"error": str(exc)}), 502
    
    # --- System & Admin Document Endpoints ---
    @app.get("/health")
    def health():
        counts = storage.counts()
        return jsonify({
            "status": "ok",
            "device": device,
            "cuda_available": torch.cuda.is_available(),
            "model": Config.EMBEDDING_MODEL,
            "kb_enabled": Config.USE_KNOWLEDGE_BASE,
            "llm_enabled": llm is not None,
            "llm_model": llm.model if llm else None,
            **counts,
        })

    @app.get("/api/documents")
    def documents():
        return jsonify({"documents": storage.list_documents()})

    @app.post("/api/ingest")
    def ingest():
        uploads = request.files.getlist("files")
        if not uploads or all(not item.filename for item in uploads):
            return jsonify({"error": "Select at least one PDF or DOCX file."}), 400

        outcomes = []
        needs_rebuild = False

        for uploaded in uploads:
            if not uploaded.filename:
                continue

            safe_name = secure_filename(uploaded.filename)
            if not safe_name:
                outcomes.append({
                    "filename": uploaded.filename,
                    "status": "failed",
                    "error": "Invalid filename.",
                })
                continue

            suffix = Path(safe_name).suffix.lower()
            if suffix not in ALLOWED_EXTENSIONS:
                outcomes.append({
                    "filename": safe_name,
                    "status": "failed",
                    "error": "Only PDF and DOCX are supported.",
                })
                continue

            stored_path = Config.UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"

            try:
                uploaded.save(stored_path)
                validate_file(stored_path)
                digest = storage.sha256_file(stored_path)

                if storage.has_document_hash(digest):
                    outcomes.append({
                        "filename": safe_name,
                        "status": "skipped",
                        "message": "This exact file has already been indexed.",
                    })
                    continue

                blocks, file_type = extract_document(
                    stored_path,
                    enable_ocr=Config.ENABLE_OCR,
                    tess_cmd=Config.TESSERACT_CMD,
                    ocr_lang=Config.OCR_LANG,
                )

                chunks = chunk_blocks(
                    blocks,
                    chunk_size=Config.CHUNK_SIZE,
                    overlap=Config.CHUNK_OVERLAP,
                    min_chars=Config.MIN_CHUNK_CHARS,
                )

                if not chunks:
                    raise ValueError(
                        "No usable text was extracted. For scanned PDFs, enable OCR."
                    )

                texts = [chunk["text"] for chunk in chunks]
                with MODEL_LOCK:
                    embeddings = model.encode(
                        texts,
                        batch_size=Config.EMBEDDING_BATCH_SIZE,
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    )

                document_id = storage.insert_document(
                    filename=safe_name,
                    digest=digest,
                    file_type=file_type,
                    chunks=chunks,
                    embeddings=embeddings,
                )

                if document_id is None:
                    outcomes.append({
                        "filename": safe_name,
                        "status": "skipped",
                        "message": "Duplicate document.",
                    })
                    continue

                needs_rebuild = True
                outcomes.append({
                    "filename": safe_name,
                    "status": "indexed",
                    "document_id": document_id,
                    "chunks": len(chunks),
                })

            except Exception as exc:
                logger.exception("Failed to ingest %s", safe_name)
                outcomes.append({
                    "filename": safe_name,
                    "status": "failed",
                    "error": str(exc),
                })
            finally:
                stored_path.unlink(missing_ok=True)

        if needs_rebuild:
            retriever.rebuild_index()

        summary = {
            "total_submitted": len(outcomes),
            "indexed": sum(1 for o in outcomes if o["status"] == "indexed"),
            "skipped": sum(1 for o in outcomes if o["status"] == "skipped"),
            "failed": sum(1 for o in outcomes if o["status"] == "failed"),
        }

        return jsonify({
            "summary": summary,
            "results": outcomes,
            "totals": storage.counts(),
        })

    @app.delete("/api/documents/<int:document_id>")
    def delete_document(document_id):
        deleted = storage.delete_document(document_id)
        if not deleted:
            return jsonify({"error": "Document not found."}), 404
        retriever.rebuild_index()
        return jsonify({
            "message": "Document deleted and search index rebuilt.",
            "totals": storage.counts(),
        })

    @app.post("/api/rebuild")
    def rebuild():
        retriever.rebuild_index()
        return jsonify({
            "message": "FAISS and BM25 corpus refreshed.",
            "totals": storage.counts(),
        })

    def _run_retrieval_gated(query: str, top_k: int, use_kb: bool) -> list[dict]:
        if not use_kb:
            return []
        return retriever.search(query, top_k=top_k)

    # --- User Chatbot & Admin Search Endpoints ---
    @app.post("/api/chat")
    def chat():
        payload = request.get_json(silent=True) or {}
        query = str(payload.get("query", "")).strip()
        lang = str(payload.get("lang", "en")).strip()
        history = payload.get("history", [])
        if not isinstance(history, list):
            history = []

        if not query:
            return jsonify({"error": "Query is required."}), 400

        use_kb = payload.get("use_kb", Config.USE_KNOWLEDGE_BASE)
        if isinstance(use_kb, str):
            use_kb = use_kb.lower() not in {"false", "0", "no"}

        matched_results = _run_retrieval_gated(query, Config.DEFAULT_TOP_K, bool(use_kb))
        cms = storage.get_cms()

        if llm is None:
            fallback = (
                "AI service is currently offline. Please connect with a live agent."
                if lang != "bn"
                else "এআই সেবা বর্তমানে বন্ধ আছে। অনুগ্রহ করে এজেন্টের সাথে কথা বলুন।"
            )
            return jsonify({
                "answer": fallback,
                "kb_used": False,
                "results": [],
                "llm_enabled": False,
            })

        try:
            response = llm.generate_chat_answer(
                query=query,
                chunks=matched_results,
                history=history,
                lang=lang,
                system_prompt=cms.get("system_prompt") if matched_results else None,
            )
            return jsonify({
                "answer": response["answer"],
                "llm_model": response["model"],
                "kb_used": bool(matched_results),
                "results": matched_results,
                "llm_enabled": True,
            })
        except RuntimeError as exc:
            logger.error("Chat LLM error: %s", exc)
            return jsonify({"error": "Unable to generate response right now."}), 502

    @app.post("/api/search")
    @app.post("/api/ask")
    def search():
        payload = request.get_json(silent=True) or request.form
        query = str(payload.get("query", "")).strip()

        if not query:
            return jsonify({"error": "Query is required."}), 400

        try:
            top_k = int(payload.get("top_k", Config.DEFAULT_TOP_K))
        except (TypeError, ValueError):
            return jsonify({"error": "top_k must be an integer."}), 400

        if not 1 <= top_k <= 20:
            return jsonify({"error": "top_k must be between 1 and 20."}), 400

        lang = str(payload.get("lang", "en")).strip().lower()
        if lang not in {"en", "bn"}:
            lang = "en"

        history = payload.get("history")
        if not isinstance(history, list):
            history = []

        use_kb = payload.get("use_kb", Config.USE_KNOWLEDGE_BASE)
        if isinstance(use_kb, str):
            use_kb = use_kb.lower() not in {"false", "0", "no"}

        generate = payload.get("generate", True)
        if isinstance(generate, str):
            generate = generate.lower() not in {"false", "0", "no"}

        matched_results = _run_retrieval_gated(query, top_k, bool(use_kb))

        answer_payload = None
        if generate and llm is not None:
            try:
                if history:
                    answer_payload = llm.generate_chat_answer(
                        query=query,
                        chunks=matched_results,
                        history=history,
                        lang=lang,
                    )
                else:
                    answer_payload = llm.generate_answer(query, matched_results)
            except RuntimeError as exc:
                answer_payload = {
                    "answer": None,
                    "error": str(exc),
                    "model": llm.model,
                }

        return jsonify({
            "query": query,
            "kb_used": bool(matched_results),
            "answer": answer_payload["answer"] if answer_payload else None,
            "llm_model": answer_payload.get("model") if answer_payload else None,
            "llm_error": answer_payload.get("error") if answer_payload else None,
            "language_support": ["Bengali", "English", "cross-lingual"],
            "retrieval": "LaBSE semantic + BM25 lexical + RRF fusion",
            "results": matched_results,
        })

    return app


app = create_app()

if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    if debug:
        logger.warning("Debug mode is enabled. Do not use it in production.")
    app.run(host=host, port=port, debug=debug, threaded=True)