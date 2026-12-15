"""FastAPI app. Routes stay thin; the real logic lives in the app/ modules."""

from fastapi import FastAPI

from app import __version__

app = FastAPI(title="Football RAG", version=__version__)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}
