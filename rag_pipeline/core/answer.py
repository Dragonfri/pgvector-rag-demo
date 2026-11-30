from rag_pipeline.core.models import AnswerRequest, AnswerResult
from rag_pipeline.core.ports import (
    AnswerGenerator,
    PromptBuilder,
    RetrievedImageProvider,
)
from rag_pipeline.core.search import SearchPipeline


class AnswerPipeline:
    def __init__(
        self,
        search: SearchPipeline,
        images: RetrievedImageProvider,
        prompts: PromptBuilder,
        generator: AnswerGenerator,
    ) -> None:
        self._search = search
        self._images = images
        self._prompts = prompts
        self._generator = generator

    def answer(self, request: AnswerRequest) -> AnswerResult:
        search_result = self._search.search(request.search)
        if not search_result.sources:
            raise ValueError("질문과 관련된 문서 청크를 찾지 못했습니다.")

        images = ()
        if request.options.attach_images:
            images = tuple(
                self._images.load(
                    search_result.sources,
                    request.options.max_images,
                    request.options.max_image_side,
                )
            )
        messages = tuple(
            self._prompts.build(
                request.search.query,
                search_result.sources,
                request.options.max_context_chars,
                images,
            )
        )
        answer = self._generator.generate(messages)
        return AnswerResult(answer, search_result.sources)
