from __future__ import annotations

import asyncio
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from llama_index.core import (
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.ingestion import IngestionCache, IngestionPipeline
from llama_index.core.ingestion.pipeline import DocstoreStrategy
from llama_index.core.llms import LLM
from llama_index.core.node_parser import SentenceWindowNodeParser
from llama_index.core.postprocessor import MetadataReplacementPostProcessor
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.core.schema import (
    BaseNode,
    Document,
    MetadataMode,
    NodeWithScore,
    QueryBundle,
)
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.vector_stores import SimpleVectorStore
from llama_index.retrievers.bm25 import BM25Retriever

from docqa.events import NoEvidenceFound, RetrievedEvidence
from docqa.models import RetrievedChunk


SUPPORTED_EXTENSIONS = {
    ".csv",
    ".docx",
    ".html",
    ".json",
    ".md",
    ".pdf",
    ".pptx",
    ".txt",
    ".xlsx",
}

QUERY_STOP_TERMS = {
    "如何",
    "什么",
    "怎么",
    "是否",
    "哪些",
    "为何",
    "请问",
    "能否",
    "可以",
    "一个",
    "进行",
    "关于",
    "以及",
    "how",
    "what",
    "why",
    "when",
    "where",
    "which",
    "the",
    "and",
    "for",
    "with",
}


def split_sentences(text: str) -> list[str]:
    """Split Chinese and English text without requiring an NLTK download."""

    lines = re.split(r"\n+", text)
    parts = [
        part
        for line in lines
        for part in re.split(r"(?<=[。！？!?；;])\s*", line)
    ]
    return [part.strip() for part in parts if part and part.strip()]


@dataclass(slots=True)
class KnowledgeRuntime:
    document_count: int
    nodes: list[BaseNode]
    bm25_retriever: BM25Retriever | None
    vector_index: VectorStoreIndex | None
    retrieval_mode: str
    warnings: list[str]
    pipeline_stats: dict


class DocumentKnowledgeBase:
    """LlamaIndex ingestion and hybrid retrieval layer."""

    def __init__(
        self,
        docs_dir: Path,
        *,
        embed_model: BaseEmbedding | None = None,
        llm: LLM | None = None,
        storage_dir: Path | None = None,
        window_size: int = 3,
        candidate_top_k: int = 10,
        similarity_cutoff: float = 0.01,
    ) -> None:
        self.docs_dir = docs_dir
        self.embed_model = embed_model
        self.llm = llm
        self.storage_dir = storage_dir or docs_dir.parent / ".docqa_index"
        self.candidate_top_k = candidate_top_k
        self.similarity_cutoff = similarity_cutoff
        self.window_processor = MetadataReplacementPostProcessor(
            target_metadata_key="window"
        )
        self.node_parser = SentenceWindowNodeParser.from_defaults(
            sentence_splitter=split_sentences,
            window_size=window_size,
            window_metadata_key="window",
            original_text_metadata_key="original_text",
        )
        self._runtime = KnowledgeRuntime(
            document_count=0,
            nodes=[],
            bm25_retriever=None,
            vector_index=None,
            retrieval_mode="disabled",
            warnings=[],
            pipeline_stats={},
        )
        self._lock = asyncio.Lock()

    @property
    def runtime(self) -> KnowledgeRuntime:
        return self._runtime

    @property
    def document_names(self) -> list[str]:
        return [path.name for path in self._document_files()]

    def preview_document(self, file_name: str, max_chars: int = 20000) -> dict:
        safe_name = Path(file_name).name
        if safe_name != file_name:
            raise ValueError("非法文档名称。")
        path = self.docs_dir / safe_name
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise FileNotFoundError(f"文档不存在：{safe_name}")
        documents = SimpleDirectoryReader(
            input_files=[str(path)],
            file_metadata=self._file_metadata,
            raise_on_error=True,
        ).load_data(show_progress=False)
        content = "\n\n".join(
            document.get_content(metadata_mode=MetadataMode.NONE).strip()
            for document in documents
            if document.get_content(metadata_mode=MetadataMode.NONE).strip()
        )
        return {
            "file_name": safe_name,
            "file_type": path.suffix.lower().lstrip("."),
            "size_bytes": path.stat().st_size,
            "content": content[:max_chars],
            "truncated": len(content) > max_chars,
        }

    async def rebuild(self) -> KnowledgeRuntime:
        async with self._lock:
            runtime = await asyncio.to_thread(self._build_runtime)
            self._runtime = runtime
            return runtime

    async def ingest_files(
        self, files: Iterable[tuple[str, bytes]]
    ) -> tuple[KnowledgeRuntime, list[str]]:
        saved_files: list[str] = []
        self.docs_dir.mkdir(parents=True, exist_ok=True)

        for raw_name, content in files:
            file_name = Path(raw_name).name
            suffix = Path(file_name).suffix.lower()
            if not file_name or suffix not in SUPPORTED_EXTENSIONS:
                raise ValueError(
                    f"不支持文件 {raw_name!r}，可用扩展名："
                    + ", ".join(sorted(SUPPORTED_EXTENSIONS))
                )

            destination = self.docs_dir / file_name
            temporary = destination.with_name(f".{destination.name}.uploading")
            temporary.write_bytes(content)
            temporary.replace(destination)
            saved_files.append(file_name)

        runtime = await self.rebuild()
        return runtime, saved_files

    def _document_files(self) -> list[Path]:
        if not self.docs_dir.exists():
            return []
        return sorted(
            path
            for path in self.docs_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )

    def _build_runtime(self) -> KnowledgeRuntime:
        paths = self._document_files()
        if not paths:
            return KnowledgeRuntime(
                document_count=0,
                nodes=[],
                bm25_retriever=None,
                vector_index=None,
                retrieval_mode="disabled",
                warnings=[],
                pipeline_stats={
                    "storage_dir": str(self.storage_dir),
                    "docstore_nodes": 0,
                    "cache_entries": 0,
                },
            )

        reader = SimpleDirectoryReader(
            input_files=[str(path) for path in paths],
            filename_as_id=True,
            file_metadata=self._file_metadata,
            raise_on_error=True,
        )
        documents = reader.load_data(show_progress=False)
        docstore, cache, pipeline_warnings = self._load_ingestion_storage()
        docstore_nodes_before = len(docstore.docs)
        cache_entries_before = len(
            cache.cache.get_all(collection=cache.collection)
        )
        pipeline = IngestionPipeline(
            name="document-qa-sentence-window",
            transformations=[self.node_parser],
            cache=cache,
            docstore=docstore,
            docstore_strategy=DocstoreStrategy.DUPLICATES_ONLY,
        )
        nodes = list(pipeline.run(documents=documents, show_progress=False))
        if not nodes or any(isinstance(node, Document) for node in nodes):
            # DUPLICATES_ONLY may return no new nodes when the Docstore already
            # knows the documents. Runtime retrieval still needs typed sentence
            # nodes, so re-run the declared parser rather than reusing Documents.
            nodes = list(
                self.node_parser.get_nodes_from_documents(
                    documents,
                    show_progress=False,
                )
            )
        if not nodes:
            raise ValueError("文档解析后没有得到任何文本节点。")

        hidden_keys = {"window", "original_text"}
        for node in nodes:
            node.excluded_embed_metadata_keys = sorted(
                set(node.excluded_embed_metadata_keys) | hidden_keys
            )
            node.excluded_llm_metadata_keys = sorted(
                set(node.excluded_llm_metadata_keys) | hidden_keys
            )

        self.storage_dir.mkdir(parents=True, exist_ok=True)
        docstore.persist(str(self.storage_dir / "docstore.json"))
        cache.persist(str(self.storage_dir / "ingestion_cache.json"))
        pipeline_stats = {
            "storage_dir": str(self.storage_dir),
            "pipeline_nodes": len(nodes),
            "docstore_documents_before": docstore_nodes_before,
            "docstore_documents": len(docstore.docs),
            "cache_entries_before": cache_entries_before,
            "cache_entries": len(
                cache.cache.get_all(collection=cache.collection)
            ),
        }

        retrieval_warnings: list[str] = []
        bm25 = BM25Retriever(
            nodes=nodes,
            language=[],
            skip_stemming=True,
            token_pattern=r"[A-Za-z0-9_]+|[\u4e00-\u9fff]",
            similarity_top_k=max(self.candidate_top_k, 1),
            verbose=False,
        )

        vector_index: VectorStoreIndex | None = None
        if self.embed_model is not None:
            try:
                vector_index = VectorStoreIndex(
                    nodes=nodes,
                    embed_model=self.embed_model,
                    storage_context=StorageContext.from_defaults(
                        vector_store=SimpleVectorStore()
                    ),
                    show_progress=False,
                )
            except Exception as exc:  # Keep lexical QA available if embedding fails.
                retrieval_warnings.append(
                    f"向量索引构建失败，已降级为 BM25：{type(exc).__name__}: {exc}"
                )
                warnings.warn(retrieval_warnings[-1], stacklevel=2)

        retrieval_mode = "hybrid-bm25-vector" if vector_index else "bm25"
        return KnowledgeRuntime(
            document_count=len(documents),
            nodes=nodes,
            bm25_retriever=bm25,
            vector_index=vector_index,
            retrieval_mode=retrieval_mode,
            warnings=[*pipeline_warnings, *retrieval_warnings],
            pipeline_stats=pipeline_stats,
        )

    def _load_ingestion_storage(
        self,
    ) -> tuple[SimpleDocumentStore, IngestionCache, list[str]]:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        docstore_path = self.storage_dir / "docstore.json"
        cache_path = self.storage_dir / "ingestion_cache.json"
        storage_warnings: list[str] = []
        try:
            docstore = (
                SimpleDocumentStore.from_persist_path(str(docstore_path))
                if docstore_path.exists()
                else SimpleDocumentStore()
            )
        except Exception as exc:
            storage_warnings.append(
                f"Docstore 恢复失败，已重建：{type(exc).__name__}: {exc}"
            )
            docstore = SimpleDocumentStore()
        try:
            cache = (
                IngestionCache.from_persist_path(str(cache_path))
                if cache_path.exists()
                else IngestionCache()
            )
        except Exception as exc:
            storage_warnings.append(
                f"IngestionCache 恢复失败，已重建：{type(exc).__name__}: {exc}"
            )
            cache = IngestionCache()
        return docstore, cache, storage_warnings

    def _file_metadata(self, path: str) -> dict[str, str]:
        source = Path(path)
        try:
            relative = source.relative_to(self.docs_dir).as_posix()
        except ValueError:
            relative = source.name
        return {"file_name": source.name, "source_path": relative}

    async def retrieve(
        self, query: str, top_k: int
    ) -> RetrievedEvidence | NoEvidenceFound:
        return await self.retrieve_many(
            [query], top_k, strategy="standard"
        )

    async def retrieve_many(
        self,
        queries: list[str],
        top_k: int,
        *,
        strategy: str = "multi_query",
    ) -> RetrievedEvidence | NoEvidenceFound:
        runtime = self._runtime
        normalized_queries = list(
            dict.fromkeys(query.strip() for query in queries if query.strip())
        )
        if not normalized_queries:
            normalized_queries = [""]
        primary_query = normalized_queries[0]
        if not runtime.nodes or runtime.bm25_retriever is None:
            return NoEvidenceFound(
                question=primary_query,
                retrieval_query=primary_query,
                reason="知识库尚未索引任何文档。",
                retrieval_mode=runtime.retrieval_mode,
                retrieval_queries=normalized_queries,
                strategy=strategy,
            )

        candidates = await asyncio.to_thread(
            self._retrieve_multi_sync,
            normalized_queries,
            max(top_k * 2, top_k),
            strategy,
        )
        if not candidates:
            return NoEvidenceFound(
                question=primary_query,
                retrieval_query=primary_query,
                reason="多查询检索没有找到达到阈值的可靠证据。",
                retrieval_mode=runtime.retrieval_mode,
                retrieval_queries=normalized_queries,
                strategy=strategy,
            )

        evidence: list = []
        for citation_id, item in enumerate(candidates[:top_k], start=1):
            metadata = item.node.metadata
            content = item.node.get_content(metadata_mode=MetadataMode.NONE).strip()
            snippet = str(metadata.get("original_text") or content)
            snippet = re.sub(r"\s+", " ", snippet).strip()[:360]
            page = metadata.get("page_label") or metadata.get("page")
            evidence.append(
                {
                    "citation_id": citation_id,
                    "node_id": item.node.node_id,
                    "file_name": str(
                        metadata.get("file_name") or metadata.get("filename") or "未知文档"
                    ),
                    "page_label": str(page) if page is not None else None,
                    "snippet": snippet,
                    "content": content,
                    "score": round(float(item.score or 0.0), 4),
                }
            )

        return RetrievedEvidence(
            question=primary_query,
            retrieval_query=primary_query,
            retrieval_queries=normalized_queries,
            top_k=top_k,
            evidence=[RetrievedChunk.model_validate(item) for item in evidence],
            retrieval_mode=self._strategy_retrieval_mode(runtime.retrieval_mode, strategy),
            strategy=strategy,
        )

    @staticmethod
    def _strategy_retrieval_mode(base_mode: str, strategy: str) -> str:
        if strategy == "multi_query":
            return f"{base_mode}+multi-query-rrf"
        if strategy == "precise":
            return f"{base_mode}+multi-query-rrf+context-compression"
        return base_mode

    def _retrieve_multi_sync(
        self,
        queries: list[str],
        top_k: int,
        strategy: str,
    ) -> list[NodeWithScore]:
        if len(queries) == 1:
            return self._retrieve_sync(queries[0], top_k)

        fused: dict[str, float] = {}
        node_map: dict[str, NodeWithScore] = {}
        for query_index, query in enumerate(queries):
            query_results = self._retrieve_sync(query, top_k)
            query_weight = 1.25 if query_index == 0 else 1.0
            for rank, item in enumerate(query_results):
                node_id = item.node.node_id
                reciprocal_rank = query_weight / (60 + rank + 1)
                fused[node_id] = fused.get(node_id, 0.0) + reciprocal_rank
                if node_id not in node_map:
                    node_map[node_id] = NodeWithScore(
                        node=item.node.model_copy(deep=True),
                        score=float(item.score or 0.0),
                    )

        if not fused:
            return []

        query_terms: set[str] = set()
        for query in queries:
            query_terms |= self._content_terms(query)

        reranked: list[NodeWithScore] = []
        for node_id, rank_score in fused.items():
            item = node_map[node_id]
            content_terms = self._content_terms(
                item.node.get_content(metadata_mode=MetadataMode.NONE)
            )
            coverage = (
                len(query_terms & content_terms) / len(query_terms)
                if query_terms
                else 0.0
            )
            combined = rank_score + coverage * 0.002
            reranked.append(NodeWithScore(node=item.node, score=combined))

        reranked.sort(key=lambda item: item.score or 0.0, reverse=True)
        reranked = reranked[:top_k]
        if strategy == "precise":
            reranked = [
                NodeWithScore(
                    node=self._compress_node(item.node, query_terms),
                    score=item.score,
                )
                for item in reranked
            ]

        max_score = max(float(item.score or 0.0) for item in reranked)
        for item in reranked:
            item.score = float(item.score or 0.0) / max_score
        return reranked

    @staticmethod
    def _compress_node(node, query_terms: set[str]):
        content = node.get_content(metadata_mode=MetadataMode.NONE)
        if len(content) <= 700:
            return node
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[。！？!?；;])\s*|\n+", content)
            if sentence.strip()
        ]
        if len(sentences) <= 2 or not query_terms:
            return node

        scored = [
            (
                len(query_terms & DocumentKnowledgeBase._content_terms(sentence)),
                index,
                sentence,
            )
            for index, sentence in enumerate(sentences)
        ]
        ranked_indices = [
            index
            for overlap, index, _ in sorted(scored, reverse=True)
            if overlap > 0
        ][:2]
        if not ranked_indices:
            return node
        selected = {
            neighbor
            for index in ranked_indices
            for neighbor in (index - 1, index, index + 1)
            if 0 <= neighbor < len(sentences)
        }

        compressed = node.model_copy(deep=True)
        compressed.set_content(
            " ".join(
                sentence
                for index, sentence in enumerate(sentences)
                if index in selected
            )
        )
        return compressed

    def _retrieve_sync(self, query: str, top_k: int) -> list[NodeWithScore]:
        runtime = self._runtime
        assert runtime.bm25_retriever is not None

        if runtime.vector_index is not None:
            vector_retriever = runtime.vector_index.as_retriever(
                similarity_top_k=top_k
            )
            retriever = QueryFusionRetriever(
                retrievers=[runtime.bm25_retriever, vector_retriever],
                llm=self.llm,
                mode=FUSION_MODES.RELATIVE_SCORE,
                similarity_top_k=top_k,
                num_queries=1,
                use_async=False,
                retriever_weights=[0.45, 0.55],
            )
        else:
            retriever = runtime.bm25_retriever

        query_bundle = QueryBundle(query_str=query)
        raw_results = retriever.retrieve(query_bundle)
        filtered = [
            item
            for item in raw_results
            if float(item.score or 0.0) > self.similarity_cutoff
            and self._has_meaningful_overlap(
                query, item.node.get_content(metadata_mode=MetadataMode.NONE)
            )
        ]
        if not filtered:
            return []

        max_score = max(float(item.score or 0.0) for item in filtered)
        expanded: list[NodeWithScore] = []
        for item in filtered:
            copied_node = item.node.model_copy(deep=True)
            copied_item = NodeWithScore(
                node=copied_node,
                score=float(item.score or 0.0) / max_score,
            )
            expanded.append(copied_item)

        return self.window_processor.postprocess_nodes(
            expanded, query_bundle=query_bundle
        )

    @staticmethod
    def _has_meaningful_overlap(query: str, content: str) -> bool:
        query_terms = DocumentKnowledgeBase._content_terms(query)
        if not query_terms:
            return True
        return bool(query_terms & DocumentKnowledgeBase._content_terms(content))

    @staticmethod
    def _content_terms(text: str) -> set[str]:
        normalized = text.lower()
        english = {
            word
            for word in re.findall(r"[a-z0-9_]{2,}", normalized)
            if word not in QUERY_STOP_TERMS
        }
        chinese_terms: set[str] = set()
        for sequence in re.findall(r"[\u4e00-\u9fff]+", normalized):
            chinese_terms.update(
                sequence[index : index + 2]
                for index in range(len(sequence) - 1)
            )
        return (english | chinese_terms) - QUERY_STOP_TERMS
