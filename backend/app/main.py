"""FastAPI app. Routes stay thin; the real logic lives in the app/ modules.

GET  /health            is the server up (does not load models)
POST /ask               answer + citations + retrieved chunks with scores
GET  /debug/retrieve    retrieval only, no LLM (see why chunks were found)
"""

import logging
from contextlib import asynccontextmanager
from typing import Annotated

import anthropic
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__, deps
from app.config import RetrievalMode, get_settings
from app.generation.answerer import Answerer
from app.generation.llm import LLMNotConfigured
from app.retrieval.retriever import Filters
from app.schemas import AskRequest, AskResponse, HitOut, RetrieveResponse
from app.security import API_CSP, DOCS_PATHS, SECURITY_HEADERS, client_ip

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("app")


@asynccontextmanager
async def lifespan(_: FastAPI):
    if get_settings().preload_models:
        deps.preload()
    yield


_docs = get_settings().enable_docs
app = FastAPI(
    title="Football RAG",
    version=__version__,
    lifespan=lifespan,
    docs_url="/docs" if _docs else None,
    redoc_url="/redoc" if _docs else None,
    openapi_url="/openapi.json" if _docs else None,
)


@app.middleware("http")
async def guard(request: Request, call_next):
    """Refuse oversized bodies before reading them, and add security headers to every reply."""
    length = request.headers.get("content-length")
    if length is not None and (not length.isdigit() or int(length) > get_settings().max_body_bytes):
        response = JSONResponse({"detail": "Request too large"}, status_code=413)
    else:
        response = await call_next(request)
    for name, value in SECURITY_HEADERS.items():
        response.headers.setdefault(name, value)
    if not request.url.path.startswith(DOCS_PATHS):
        response.headers.setdefault("Content-Security-Policy", API_CSP)
    response.headers.setdefault("Cache-Control", "no-store")
    return response


# Added last, so it runs first: browsers' CORS preflight requests are answered here.
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
    max_age=600,
)


def rate_limit(bucket: str):
    def check(request: Request, limiter: Annotated[object, Depends(deps.get_limiter)]) -> None:
        ip = client_ip(request, get_settings().trusted_proxy_hops)
        retry_after = limiter.check(bucket, ip)
        if retry_after is not None:
            log.warning("rate limited bucket=%s retry_after=%ss", bucket, retry_after)
            raise HTTPException(
                429,
                f"Too many requests. Please wait {retry_after} seconds and try again.",
                headers={"Retry-After": str(retry_after)},
            )

    return check


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "models_loaded": deps.models_loaded()}


@app.post("/ask", response_model=AskResponse, dependencies=[Depends(rate_limit("ask"))])
def ask(req: AskRequest, answerer: Annotated[Answerer, Depends(deps.get_answerer)]):
    filters = req.filters.to_filters() if req.filters else None
    try:
        answer = answerer.ask(req.question, mode=req.mode, filters=filters)
    except LLMNotConfigured as exc:
        raise HTTPException(503, "Claude is not configured: set ANTHROPIC_API_KEY") from exc
    except anthropic.AuthenticationError as exc:
        raise HTTPException(503, "Claude rejected the API key") from exc
    except anthropic.RateLimitError as exc:
        raise HTTPException(429, "Rate limited by the Claude API; try again shortly") from exc
    except anthropic.APIStatusError as exc:
        log.error("Claude API error %s request_id=%s", exc.status_code, exc.request_id)
        raise HTTPException(502, f"Claude API error ({exc.status_code})") from exc
    except anthropic.APIConnectionError as exc:
        raise HTTPException(503, "Could not reach the Claude API") from exc
    return AskResponse.from_answer(answer)


@app.get(
    "/debug/retrieve",
    response_model=RetrieveResponse,
    dependencies=[Depends(rate_limit("retrieve"))],
)
def debug_retrieve(
    q: Annotated[str, Query(min_length=3, max_length=500)],
    mode: RetrievalMode = "hybrid_rerank",
    k: Annotated[int, Query(ge=1, le=50)] = 10,
    law: Annotated[int | None, Query(ge=1, le=17)] = None,
    chapter: str | None = None,
    retriever_for: Annotated[object, Depends(deps.get_retriever_factory)] = None,
):
    if mode == "none":
        raise HTTPException(400, "mode 'none' does no retrieval")
    filters = Filters(chapter=chapter, law=law) if (chapter or law) else None
    result = retriever_for(mode).search(q, filters=filters, limit=k, explain=True)
    return RetrieveResponse(
        query=q,
        mode=result.mode,
        latency_ms=round(result.latency_ms, 1),
        extra={k_: round(v, 1) for k_, v in result.extra.items()},
        chunks=[HitOut.from_hit(h) for h in result.hits],
    )
