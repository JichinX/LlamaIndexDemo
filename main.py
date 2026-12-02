from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from docqa.config import Settings
from docqa.models import ChatRequest, DocumentPreview, KnowledgeStatus, QAResult
from docqa.service import DocumentQAService


WEB_DIR = Path(__file__).resolve().parent / "web"


def create_app(settings: Settings | None = None) -> FastAPI:
    app_settings = settings or Settings()
    service = DocumentQAService(app_settings)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.service = service
        await service.initialize()
        yield

    app = FastAPI(
        title="LlamaIndex Document QA Agent",
        description=(
            "基于 LlamaIndex Workflows 的文档问答 Agent，支持引用、"
            "混合检索、对话记忆和工作流事件流。"
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    def get_service(request: Request) -> DocumentQAService:
        return request.app.state.service

    @app.get("/", include_in_schema=False)
    async def frontend() -> FileResponse:
        return FileResponse(WEB_DIR / "harness.html")

    @app.get("/ui", include_in_schema=False)
    async def frontend_ui() -> FileResponse:
        return FileResponse(WEB_DIR / "harness.html")

    @app.get("/classic", include_in_schema=False)
    async def classic_frontend() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/health", response_model=KnowledgeStatus, tags=["system"])
    async def health(request: Request) -> KnowledgeStatus:
        return get_service(request).status()

    @app.post("/documents", tags=["documents"])
    async def upload_documents(
        request: Request, files: list[UploadFile] = File(...)
    ):
        if not files:
            raise HTTPException(status_code=400, detail="至少上传一个文档。")

        limit = app_settings.max_upload_mb * 1024 * 1024
        payloads: list[tuple[str, bytes]] = []
        for upload in files:
            content = await upload.read(limit + 1)
            if len(content) > limit:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"{upload.filename} 超过 "
                        f"{app_settings.max_upload_mb} MB 限制。"
                    ),
                )
            payloads.append((upload.filename or "document.txt", content))

        try:
            return await get_service(request).ingest(payloads)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/documents/rebuild", response_model=KnowledgeStatus, tags=["documents"])
    async def rebuild_documents(request: Request) -> KnowledgeStatus:
        try:
            return await get_service(request).rebuild()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get(
        "/documents/preview/{file_name}",
        response_model=DocumentPreview,
        tags=["documents"],
    )
    async def preview_document(
        request: Request, file_name: str
    ) -> DocumentPreview:
        try:
            return await get_service(request).preview_document(file_name)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/chat", response_model=QAResult, tags=["agent"])
    async def chat(request: Request, body: ChatRequest) -> QAResult:
        return await get_service(request).ask(
            body.question,
            body.session_id,
            body.top_k,
            body.strategy.value,
        )

    @app.post("/chat/stream", tags=["agent"])
    async def chat_stream(request: Request, body: ChatRequest):
        return StreamingResponse(
            get_service(request).stream_sse(
                body.question,
                body.session_id,
                body.top_k,
                body.strategy.value,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()
