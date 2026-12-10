"""Generation service (Member 2, Task 2).

POST /generate: produces a grounded, cited answer from retrieved chunks using the
Groq chat-completions API (OpenAI-compatible REST). Abstains without calling the
LLM when retrieval found no sufficient context, supports MOCK_LLM for load
testing, and degrades to a graceful HTTP 503 when the LLM provider is down.
"""
import asyncio
import json
import os
import re
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Histogram, generate_latest

from common.logger import get_logger
from common.metrics import (
    RAG_ERRORS_TOTAL,
    RAG_LLM_COST_USD_TOTAL,
    RAG_REQUESTS_TOTAL,
    RAG_TOKENS_TOTAL,
    STAGE_LATENCY_SECONDS,
)
from common.schemas import ChunkItem, CitationItem, GenerateRequest, GenerateResponse, HealthResponse

SERVICE = "generation"
ABSTAIN_ANSWER = "Insufficient information in the policy documents to answer this question."

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "15"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
LLM_BACKOFF_S = float(os.getenv("LLM_BACKOFF_S", "1.0"))
LLM_MAX_RETRY_AFTER_S = float(os.getenv("LLM_MAX_RETRY_AFTER_S", "20"))
LLM_MAX_COMPLETION_TOKENS = int(os.getenv("LLM_MAX_COMPLETION_TOKENS", "1024"))
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low")
# USD per 1M tokens (Groq list price for openai/gpt-oss-20b at time of writing).
LLM_INPUT_COST_PER_1M = float(os.getenv("LLM_INPUT_COST_PER_1M", "0.075"))
LLM_OUTPUT_COST_PER_1M = float(os.getenv("LLM_OUTPUT_COST_PER_1M", "0.30"))
MOCK_LLM = os.getenv("MOCK_LLM", "false").strip().lower() in ("1", "true", "yes")
MOCK_LLM_DELAY_S = float(os.getenv("MOCK_LLM_DELAY_S", "0.15"))

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}

LLM_CALL_LATENCY_SECONDS = Histogram(
    "llm_call_latency_seconds",
    "Latency of a single upstream LLM API call in seconds",
    ["outcome"],
    buckets=(0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0),
)

SYSTEM_PROMPT = (
    "You are an insurance policy assistant for UBL Insurers. Answer the user's question using ONLY "
    "the numbered policy excerpts provided. Do not use outside knowledge and never invent coverage, "
    "amounts, limits, or conditions.\n"
    "Rules:\n"
    "1. If the excerpts do not contain the information needed to answer, you MUST abstain.\n"
    "2. When you answer, be concise and specific, and cite every claim inline in the form "
    "[document_id, page, section] using the metadata shown for each excerpt.\n"
    "3. Respond with a single JSON object only, with keys:\n"
    '   "answer": string (your answer, or "' + ABSTAIN_ANSWER + '" when abstaining),\n'
    '   "abstained": boolean,\n'
    '   "sources": array of the excerpt numbers you used (empty when abstaining).'
)

logger = get_logger(SERVICE)
state: Dict[str, Any] = {"http": None}


class LLMUnavailable(Exception):
    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.error_type = error_type


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["http"] = httpx.AsyncClient(limits=httpx.Limits(max_connections=100, max_keepalive_connections=20))
    logger.info(
        f"Generation ready (provider={LLM_PROVIDER}, model={LLM_MODEL}, mock={MOCK_LLM}, "
        f"api_key_configured={bool(os.getenv('GROQ_API_KEY'))})"
    )
    yield
    await state["http"].aclose()


app = FastAPI(title="Generation Service", lifespan=lifespan)


def dedupe_citations(chunks: List[ChunkItem]) -> List[CitationItem]:
    seen = set()
    citations: List[CitationItem] = []
    for c in chunks:
        key = (c.document_id, c.page, c.section)
        if key not in seen:
            seen.add(key)
            citations.append(CitationItem(document_id=c.document_id, page=c.page, section=c.section))
    return citations


def build_user_prompt(query: str, chunks: List[ChunkItem]) -> str:
    blocks = [
        f"[{i}] (document_id: {c.document_id}, page: {c.page}, section: {c.section})\n{c.text}"
        for i, c in enumerate(chunks, 1)
    ]
    return "Policy excerpts:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {query}"


def parse_llm_output(content: str, chunks: List[ChunkItem]) -> Tuple[str, bool, List[CitationItem]]:
    """Parse the model's JSON reply; fall back gracefully if it is not valid JSON."""
    data: Optional[Dict[str, Any]] = None
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        match = re.search(r"\{.*\}", content or "", re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                data = None

    if not isinstance(data, dict):
        answer = (content or "").strip() or ABSTAIN_ANSWER
        abstained = answer == ABSTAIN_ANSWER or "insufficient information" in answer.lower()
        return (ABSTAIN_ANSWER, True, []) if abstained else (answer, False, dedupe_citations(chunks))

    answer = str(data.get("answer") or "").strip()
    abstained = bool(data.get("abstained")) or not answer or "insufficient information" in answer.lower()
    if abstained:
        return ABSTAIN_ANSWER, True, []

    used: List[ChunkItem] = []
    for src in data.get("sources") or []:
        try:
            idx = int(src) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= idx < len(chunks):
            used.append(chunks[idx])
    return answer, False, dedupe_citations(used or chunks)


def mock_generate(query: str, chunks: List[ChunkItem]) -> Tuple[str, bool, List[CitationItem], int, int]:
    top = chunks[0]
    snippet = top.text[:300].rsplit(" ", 1)[0] if len(top.text) > 300 else top.text
    answer = (
        f"[MOCK] Based on the policy documents: {snippet} "
        f"[{top.document_id}, {top.page}, {top.section}]"
    )
    input_tokens = (len(SYSTEM_PROMPT) + len(build_user_prompt(query, chunks))) // 4
    output_tokens = len(answer) // 4
    return answer, False, dedupe_citations(chunks[:3]), input_tokens, output_tokens


def retry_delay(attempt: int, resp: Optional[httpx.Response]) -> float:
    if resp is not None:
        header = resp.headers.get("retry-after")
        if header:
            try:
                return min(float(header), LLM_MAX_RETRY_AFTER_S)
            except ValueError:
                pass
    return LLM_BACKOFF_S * (2**attempt)


async def call_llm(query: str, chunks: List[ChunkItem], request_id: str) -> Tuple[str, int, int]:
    """Call Groq with timeout + bounded retries. Returns (content, input_tokens, output_tokens)."""
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key or api_key.startswith("place_your"):
        raise LLMUnavailable("llm_not_configured", "GROQ_API_KEY is not configured")

    body: Dict[str, Any] = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(query, chunks)},
        ],
        "temperature": 0,
        "max_completion_tokens": LLM_MAX_COMPLETION_TOKENS,
        "response_format": {"type": "json_object"},
    }
    if LLM_MODEL.startswith("openai/gpt-oss"):
        body["reasoning_effort"] = LLM_REASONING_EFFORT
        body["include_reasoning"] = False

    http: httpx.AsyncClient = state["http"]
    headers = {"Authorization": f"Bearer {api_key}", "X-Request-ID": request_id}
    last_error = "unknown"
    last_type = "llm_unavailable"
    attempts = LLM_MAX_RETRIES + 1
    for attempt in range(attempts):
        resp: Optional[httpx.Response] = None
        t0 = time.perf_counter()
        try:
            resp = await http.post(
                f"{LLM_BASE_URL}/chat/completions", json=body, headers=headers, timeout=LLM_TIMEOUT_S
            )
            if resp.status_code == 200:
                LLM_CALL_LATENCY_SECONDS.labels(outcome="success").observe(time.perf_counter() - t0)
                data = resp.json()
                usage = data.get("usage") or {}
                content = data["choices"][0]["message"].get("content") or ""
                return content, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))

            LLM_CALL_LATENCY_SECONDS.labels(outcome="http_error").observe(time.perf_counter() - t0)
            last_type = f"llm_http_{resp.status_code}"
            last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
            retryable = resp.status_code in RETRYABLE_STATUS
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            LLM_CALL_LATENCY_SECONDS.labels(outcome="network_error").observe(time.perf_counter() - t0)
            last_type = "llm_timeout" if isinstance(exc, httpx.TimeoutException) else "llm_connection_error"
            last_error = f"{type(exc).__name__}: {exc}"
            retryable = True

        RAG_ERRORS_TOTAL.labels(service=SERVICE, error_type=last_type).inc()
        will_retry = retryable and attempt < attempts - 1
        logger.warning(
            f"LLM call failed (attempt {attempt + 1}/{attempts}, retrying={will_retry})",
            extra={"request_id": request_id, "error": last_error},
        )
        if not will_retry:
            break
        await asyncio.sleep(retry_delay(attempt, resp))

    raise LLMUnavailable(last_type, last_error)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", service=SERVICE)


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/generate", response_model=GenerateResponse)
async def generate(payload: GenerateRequest, request: Request):
    request_id = request.headers.get("X-Request-ID", "none")
    start = time.perf_counter()

    def finish(status: str) -> Tuple[float, float]:
        elapsed_s = time.perf_counter() - start
        STAGE_LATENCY_SECONDS.labels(service=SERVICE).observe(elapsed_s)
        RAG_REQUESTS_TOTAL.labels(service=SERVICE, endpoint="/generate", status=status).inc()
        return elapsed_s, round(elapsed_s * 1000, 2)

    # 1. Abstain without calling the LLM when retrieval found nothing relevant.
    if not payload.sufficient_context or not payload.chunks:
        _, latency_ms = finish("200")
        logger.info(
            "Abstained: insufficient retrieved context (LLM not called)",
            extra={"request_id": request_id, "latency_ms": latency_ms},
        )
        return GenerateResponse(answer=ABSTAIN_ANSWER, abstained=True, citations=[], latency_ms=latency_ms)

    # 2. Mock mode for infrastructure load testing (no provider calls / rate limits).
    if MOCK_LLM:
        await asyncio.sleep(MOCK_LLM_DELAY_S)
        answer, abstained, citations, in_tok, out_tok = mock_generate(payload.query, payload.chunks)
        cost = 0.0
    else:
        try:
            content, in_tok, out_tok = await call_llm(payload.query, payload.chunks, request_id)
        except LLMUnavailable as exc:
            _, latency_ms = finish("503")
            RAG_ERRORS_TOTAL.labels(service=SERVICE, error_type="llm_unavailable").inc()
            logger.error(
                "LLM provider unavailable after bounded retries; returning 503",
                extra={"request_id": request_id, "latency_ms": latency_ms, "error": str(exc)},
            )
            return JSONResponse(
                status_code=503,
                headers={"Retry-After": "10"},
                content={
                    "detail": "LLM provider unavailable. Please retry later.",
                    "error_type": exc.error_type,
                    "request_id": request_id,
                },
            )
        answer, abstained, citations = parse_llm_output(content, payload.chunks)
        cost = in_tok * LLM_INPUT_COST_PER_1M / 1e6 + out_tok * LLM_OUTPUT_COST_PER_1M / 1e6
        RAG_LLM_COST_USD_TOTAL.inc(cost)

    RAG_TOKENS_TOTAL.labels(type="input").inc(in_tok)
    RAG_TOKENS_TOTAL.labels(type="output").inc(out_tok)
    _, latency_ms = finish("200")
    logger.info(
        f"Generated answer (abstained={abstained}, mock={MOCK_LLM}, in_tokens={in_tok}, "
        f"out_tokens={out_tok}, cost_usd={cost:.6f})",
        extra={
            "request_id": request_id,
            "latency_ms": latency_ms,
            "retrieved_doc_ids": [f"{c.document_id}#p{c.page}" for c in citations],
        },
    )
    return GenerateResponse(
        answer=answer,
        abstained=abstained,
        citations=citations,
        input_tokens=in_tok,
        output_tokens=out_tok,
        estimated_cost_usd=round(cost, 8),
        latency_ms=latency_ms,
    )
