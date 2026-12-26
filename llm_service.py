import hashlib
import json
import logging
import re
import time
import urllib.error
import urllib.request

logger = logging.getLogger("labse-hybrid-rag.llm")

ADMIN_SYSTEM_PROMPT = (
    "You are a precise bilingual (Bengali/English) document assistant. "
    "Answer ONLY from the provided Context. Match the user's language. "
    "Cite sources as. If missing, say not found in documents."
)

ADMIN_DIRECT_PROMPT = (
    "You are a helpful bilingual (Bengali/English) assistant. "
    "Answer clearly and concisely in the user's language."
)

DEFAULT_BANK_PROMPT = (
    "You are Prime Bank Assistant, customer service AI for Prime Bank PLC (Bangladesh).\n"
    "Rules:\n"
    "1. Reply in the customer's language (Bangla or English). Be warm, direct, and concise (max 80 words or 4 short bullets).\n"
    "2. Base facts strictly on the provided Reference Documents. Never invent interest rates, fees, or policies.\n"
    "3. Never ask for PIN, password, or OTP.\n"
    "4. If the answer is missing from Reference Documents or needs personal account access, say so politely and suggest 'Talk to an agent'."
)

DIRECT_BANK_PROMPT = (
    "You are Prime Bank Assistant, customer service AI for Prime Bank PLC (Bangladesh).\n"
    "Rules:\n"
    "1. Reply in the customer's language (Bangla or English). Be warm, direct, and concise (max 80 words or 4 short bullets).\n"
    "2. Never invent specific interest rates, fees, or unverified policies.\n"
    "3. Never ask for PIN, password, or OTP.\n"
    "4. If a question requires personal account access or exact official rates not provided, say so politely and suggest tapping 'Talk to an agent'."
)

SIMPLE_QUERY_RE = re.compile(
    r"^(hi|hello|hey|salam|assalamu\s*alaikum|thanks|thank\s*you|ok|okay|হ্যালো|হাই|সালাম|ধন্যবাদ)[!?. ]*$",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 2) // 3)


def compact_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", str(text or ""))
    text = re.sub(r"[-=_*]{4,}", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


class LLMGenerator:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "gpt-6-luna",
        fallback_models: list[str] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 320,
        max_input_tokens: int = 850,
        max_context_chars: int = 550,
        reasoning_effort: str = "none",
        cache_ttl_sec: int = 3600,
        timeout: int = 45,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.fallback_models = list(
            fallback_models or ["gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol"]
        )
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_input_tokens = max_input_tokens
        self.max_context_chars = max_context_chars
        self.reasoning_effort = reasoning_effort
        self.cache_ttl_sec = cache_ttl_sec
        self.timeout = timeout

        self._model_cooldowns: dict[str, float] = {}
        self._response_cache: dict[str, tuple[float, dict]] = {}

    def configure(
        self,
        model: str | None = None,
        fallback_models: list[str] | None = None,
        temperature: float | None = None,
    ):
        if model:
            self.model = model.strip()
        if fallback_models is not None:
            self.fallback_models = [m.strip() for m in fallback_models if m.strip()]
        if temperature is not None:
            self.temperature = float(temperature)

    def _cache_key(self, mode: str, lang: str, query: str, chunks: list[dict]) -> str:
        chunk_sig = "|".join(
            f"{c.get('source','')}:{c.get('page','')}:{str(c.get('text',''))[:80]}"
            for c in chunks[:3]
        )
        raw = f"{mode}:{lang}:{query.strip().lower()}:{chunk_sig}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _get_cached(self, key: str) -> dict | None:
        hit = self._response_cache.get(key)
        if not hit:
            return None
        expires_at, payload = hit
        if time.time() > expires_at:
            self._response_cache.pop(key, None)
            return None
        return {**payload, "cached": True}

    def _set_cached(self, key: str, payload: dict):
        if len(self._response_cache) > 500:
            oldest = next(iter(self._response_cache))
            self._response_cache.pop(oldest, None)
        self._response_cache[key] = (time.time() + self.cache_ttl_sec, payload)

    def _format_context_budgeted(self, chunks: list[dict], token_budget: int) -> str:
        if not chunks or token_budget <= 40:
            return ""

        seen_snippets = set()
        formatted = []
        used_tokens = 0

        for idx, chunk in enumerate(chunks[:3], start=1):
            cleaned = compact_text(chunk.get("text", ""))
            if not cleaned:
                continue
            dedup_key = cleaned[:120].lower()
            if dedup_key in seen_snippets:
                continue
            seen_snippets.add(dedup_key)

            snippet = cleaned[: self.max_context_chars]
            source = chunk.get("source", "doc")
            page = chunk.get("page")
            loc = f" p.{page}" if page is not None else ""
            block = f"[{idx}] ({source}{loc}): {snippet}"
            block_tokens = estimate_tokens(block)

            if used_tokens + block_tokens > token_budget:
                remaining_chars = max(0, (token_budget - used_tokens) * 3 - 40)
                if remaining_chars > 80:
                    formatted.append(
                        f"[{idx}] ({source}{loc}): {snippet[:remaining_chars]}…"
                    )
                break

            formatted.append(block)
            used_tokens += block_tokens

        return "\n".join(formatted)

    def _is_reasoning_model(self, model_name: str) -> bool:
        m = model_name.lower()
        return m.startswith(("gpt-6", "gpt-5", "o1", "o3", "o4"))

    def _build_payload(self, model_name: str, messages: list[dict]) -> dict:
        payload: dict = {
            "model": model_name,
            "messages": messages,
            "max_completion_tokens": self.max_tokens,
        }
        if self._is_reasoning_model(model_name):
            effort = (self.reasoning_effort or "none").lower()
            if ("sol" in model_name.lower() or "astra" in model_name.lower()) and effort == "none":
                effort = "low"
            payload["reasoning_effort"] = effort
        else:
            payload["temperature"] = max(0.0, min(float(self.temperature), 2.0))
        return payload

    def _extractive_fallback(self, chunks: list[dict], lang: str) -> dict:
        if not chunks:
            msg = (
                "দুঃখিত, এই মুহূর্তে সেবাটি সাময়িকভাবে ব্যস্ত আছে। অনুগ্রহ করে একটু পরে চেষ্টা করুন বা এজেন্টের সাথে কথা বলুন।"
                if lang == "bn"
                else "Sorry, the assistant is temporarily busy. Please try again shortly or tap 'Talk to an agent'."
            )
            return {"answer": msg, "model": "fallback"}

        lines = []
        for c in chunks[:2]:
            src = c.get("source", "Document")
            pg = f" (p.{c['page']})" if c.get("page") is not None else ""
            txt = compact_text(c.get("text", ""))[:300]
            lines.append(f"• {txt} [{src}{pg}]")

        header = (
            "প্রাইম ব্যাংক ডকুমেন্ট থেকে প্রাপ্ত প্রাসঙ্গিক তথ্য:\n"
            if lang == "bn"
            else "Here is the closest information from Prime Bank documents:\n"
        )
        return {"answer": header + "\n".join(lines), "model": "extractive-fallback"}

    def _call_openai(
        self,
        messages: list[dict],
        fallback_chunks: list[dict],
        lang: str = "en",
        preferred_model: str | None = None,
    ) -> dict:
        now = time.time()
        primary = preferred_model or self.model
        ordered = [primary] + [
            m for m in [self.model, *self.fallback_models] if m != primary
        ]

        candidates = []
        for m in ordered:
            if m not in candidates and self._model_cooldowns.get(m, 0) <= now:
                candidates.append(m)
        if not candidates:
            candidates = ordered[:2]

        for model_name in candidates:
            payload = self._build_payload(model_name, messages)
            url = f"{self.base_url}/chat/completions"
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )

            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    choice = body["choices"][0]["message"]
                    answer = (choice.get("content") or "").strip()
                    usage = body.get("usage") or {}
                    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                    logger.info(
                        "OpenAI %s usage | in=%s (cached=%s) out=%s",
                        model_name,
                        usage.get("prompt_tokens"),
                        cached,
                        usage.get("completion_tokens"),
                    )
                    if not answer:
                        continue
                    return {
                        "answer": answer,
                        "model": body.get("model", model_name),
                        "usage": usage,
                    }
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                if exc.code in {404, 429, 500, 502, 503}:
                    retry_after = exc.headers.get("retry-after")
                    wait_sec = (
                        3600
                        if exc.code == 404
                        else (int(retry_after) if (retry_after and retry_after.isdigit()) else 30)
                    )
                    self._model_cooldowns[model_name] = time.time() + wait_sec
                    logger.warning(
                        "OpenAI %s on %s (cooldown %ss); failing over...",
                        exc.code,
                        model_name,
                        wait_sec,
                    )
                    continue
                logger.error("OpenAI HTTP error %s: %s", exc.code, detail)
                raise RuntimeError(f"OpenAI API error ({exc.code}): {detail}") from exc
            except Exception:
                logger.exception("OpenAI request failed on %s", model_name)
                continue

        return self._extractive_fallback(fallback_chunks, lang)

    def generate_answer(self, query: str, chunks: list[dict] | None = None) -> dict:
        chunks = chunks or []
        ckey = self._cache_key("admin", "en", query, chunks)
        cached = self._get_cached(ckey)
        if cached:
            return cached

        if chunks:
            fixed = estimate_tokens(ADMIN_SYSTEM_PROMPT) + estimate_tokens(query) + 30
            ctx_budget = max(180, self.max_input_tokens - fixed)
            context_text = self._format_context_budgeted(chunks, ctx_budget)
            sys_prompt = ADMIN_SYSTEM_PROMPT
            user_content = f"Context:\n{context_text}\n\nQuestion: {query}"
        else:
            sys_prompt = ADMIN_DIRECT_PROMPT
            user_content = query

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ]
        res = self._call_openai(messages, chunks, lang="en")
        self._set_cached(ckey, res)
        return res

    def generate_chat_answer(
        self,
        query: str,
        chunks: list[dict] | None = None,
        history: list[dict] | None = None,
        lang: str = "en",
        system_prompt: str | None = None,
    ) -> dict:
        chunks = chunks or []
        if not history:
            ckey = self._cache_key("chat", lang, query, chunks)
            cached = self._get_cached(ckey)
            if cached:
                return cached

        target_model = "gpt-6-luna" if SIMPLE_QUERY_RE.match(query.strip()) else self.model
        lang_tag = "Reply in Bengali (বাংলা)." if lang == "bn" else "Reply in English."

        if chunks:
            base_prompt = (system_prompt or DEFAULT_BANK_PROMPT).strip()
        else:
            base_prompt = (system_prompt or DIRECT_BANK_PROMPT).strip()

        messages = [{"role": "system", "content": base_prompt}]

        hist_messages = []
        hist_tokens = 0
        for turn in (history or [])[-2:]:
            role = turn.get("role")
            content = compact_text(turn.get("content", ""))[:240]
            if role in {"user", "assistant"} and content:
                t_cost = estimate_tokens(content)
                if hist_tokens + t_cost <= 200:
                    hist_messages.append({"role": role, "content": content})
                    hist_tokens += t_cost

        messages.extend(hist_messages)

        if chunks:
            fixed_tokens = (
                estimate_tokens(base_prompt) + hist_tokens + estimate_tokens(query) + 35
            )
            ctx_budget = max(160, self.max_input_tokens - fixed_tokens)
            context_text = self._format_context_budgeted(chunks, ctx_budget)
            user_msg = f"{lang_tag}\nReferences:\n{context_text}\n\nCustomer: {query}"
        else:
            user_msg = f"{lang_tag}\nCustomer: {query}"

        messages.append({"role": "user", "content": user_msg})

        res = self._call_openai(
            messages, chunks, lang=lang, preferred_model=target_model
        )
        if not history:
            self._set_cached(self._cache_key("chat", lang, query, chunks), res)
        return res