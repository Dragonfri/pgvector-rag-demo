from collections.abc import Mapping, Sequence

import db.rag as rag_db
from rag_pipeline.adapters.existing import OpenAIEmbedder
from rag_pipeline.core.answer import AnswerPipeline
from rag_pipeline.core.models import RetrievedImage
from rag_pipeline.core.search import SearchPipeline
from util.rag_chunks import sanitize_rag_text
from util.rag_llm import create_chat_completion
from util.rag_prompt import build_rag_messages
from util.rag_retrieval import (
    RagImageInput,
    deduplicate_chunks,
    load_retrieved_images,
)


class PgvectorChunkRetriever:
    def retrieve(
        self,
        scope_id: str,
        query_embedding: Sequence[float],
        candidate_limit: int,
        *,
        query: str = "",
    ) -> tuple[Mapping[str, object], ...]:
        return tuple(
            rag_db.search_chunks(scope_id, list(query_embedding), candidate_limit)
        )


class ExistingResultProcessor:
    def process(
        self,
        candidates: Sequence[Mapping[str, object]],
        limit: int,
    ) -> tuple[Mapping[str, object], ...]:
        sanitized: list[dict[str, object]] = []
        for candidate in candidates:
            copied = dict(candidate)
            for field_name in ("content", "embedding_text"):
                value = copied.get(field_name)
                if isinstance(value, str):
                    copied[field_name] = sanitize_rag_text(value)
            sanitized.append(copied)
        return tuple(deduplicate_chunks(sanitized, limit))


class LocalRetrievedImageProvider:
    def load(
        self,
        sources: Sequence[Mapping[str, object]],
        max_images: int,
        max_side: int,
    ) -> tuple[RetrievedImage, ...]:
        images = load_retrieved_images(
            [dict(source) for source in sources],
            max_images=max_images,
            max_side=max_side,
        )
        return tuple(
            RetrievedImage(
                image.label,
                image.source_number,
                image.content,
                image.content_type,
            )
            for image in images
        )


class ExistingPromptBuilder:
    def build(
        self,
        question: str,
        sources: Sequence[Mapping[str, object]],
        max_context_chars: int,
        images: Sequence[RetrievedImage],
    ) -> tuple[Mapping[str, object], ...]:
        legacy_images = tuple(
            RagImageInput(
                image.label,
                image.source_number,
                image.content,
                image.content_type,
            )
            for image in images
        )
        return tuple(
            build_rag_messages(
                question,
                [dict(source) for source in sources],
                max_context_chars=max_context_chars,
                images=legacy_images,
            )
        )


class OpenAIAnswerGenerator:
    def generate(self, messages: Sequence[Mapping[str, object]]) -> str:
        return create_chat_completion([dict(message) for message in messages])


def build_existing_search_pipeline() -> SearchPipeline:
    from rag_pipeline.adapters.opensearch import build_opensearch_index
    return SearchPipeline(
        OpenAIEmbedder(),
        build_opensearch_index(),
        ExistingResultProcessor(),
    )


def build_existing_answer_pipeline() -> AnswerPipeline:
    return AnswerPipeline(
        build_existing_search_pipeline(),
        LocalRetrievedImageProvider(),
        ExistingPromptBuilder(),
        OpenAIAnswerGenerator(),
    )
