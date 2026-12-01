from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from docqa.config import Settings
from main import create_app


def test_chat_endpoint(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "guide.md").write_text(
        "LlamaIndex Workflows 使用 typed event 连接 step。引用会返回原文出处。",
        encoding="utf-8",
    )
    app = create_app(
        Settings(
            docs_dir=docs_dir,
            api_key=None,
            default_top_k=3,
            workflow_timeout=30,
        )
    )

    with TestClient(app) as client:
        response = client.post(
            "/chat",
            json={"question": "Workflows 如何连接 step？", "session_id": "api-test"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"]
    assert body["citations"]


def test_chat_stream_endpoint(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "guide.md").write_text(
        "检索不到证据时，Agent 会明确拒答。Workflows 使用 typed event。",
        encoding="utf-8",
    )
    app = create_app(
        Settings(
            docs_dir=docs_dir,
            api_key=None,
            default_top_k=3,
            workflow_timeout=30,
        )
    )

    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/chat/stream",
            json={"question": "Workflows 使用什么事件？", "session_id": "sse"},
        ) as response:
            body = "".join(response.iter_text())

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: QueryPlanned" in body
    assert "event: RetrievedEvidence" in body
    assert "event: completed" in body


def test_frontend_and_health_assets(tmp_path: Path) -> None:
    app = create_app(
        Settings(
            docs_dir=tmp_path / "docs",
            api_key=None,
            embedding_enabled=False,
            workflow_timeout=30,
        )
    )

    with TestClient(app) as client:
        home = client.get("/")
        stylesheet = client.get("/static/styles.css")
        script = client.get("/static/app.js")
        health = client.get("/health")

    assert home.status_code == 200
    assert "知问" in home.text
    assert stylesheet.status_code == 200
    assert script.status_code == 200
    assert health.status_code == 200
    assert health.json()["files"] == []
