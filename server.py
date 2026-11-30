from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from routers import rags
from rag_pipeline.adapters.existing import build_existing_ingestion_pipeline
from rag_pipeline.adapters.kordoc.runtime import build_kordoc_loader_from_environment


PROJECT_ROOT = Path(__file__).resolve().parent


def _build_kordoc_resources():
    process, loader = build_kordoc_loader_from_environment()
    return process, build_existing_ingestion_pipeline(loader=loader)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    process, pipeline = _build_kordoc_resources()
    app.state.kordoc_process = process
    app.state.ingestion_pipeline = pipeline
    try:
        yield
    finally:
        process.close()


app = FastAPI(title="pgvector RAG Demo", lifespan=lifespan)
app.include_router(rags.router)

static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
def read_root():
    return {"demo_url": "/demo/rag"}


@app.get("/demo/rag")
def rag_demo():
    return FileResponse(static_dir / "rag-demo.html")


def main():
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
