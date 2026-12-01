from __future__ import annotations

import os
from pathlib import Path

from docqa.config import Settings
from main import create_app


docs_dir = Path(os.environ["UX_DOCS_DIR"]).resolve()
base_settings = Settings()
app = create_app(
    Settings(
        docs_dir=docs_dir,
        api_key=base_settings.api_key,
        base_url=base_settings.base_url,
        llm_model=base_settings.llm_model,
        embedding_enabled=False,
        default_top_k=5,
        candidate_top_k=10,
        workflow_timeout=90,
    )
)
