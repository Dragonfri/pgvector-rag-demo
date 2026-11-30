import unittest

from rag_pipeline.core import (
    AnswerOptions,
    AnswerRequest,
    RetrievedImage,
    SearchRequest,
    SearchResult,
)
from rag_pipeline.core.answer import AnswerPipeline


class FakeSearch:
    def __init__(self, events, result):
        self.events = events
        self.result = result

    def search(self, request):
        self.events.append("search")
        return self.result


class FakeImages:
    def __init__(self, events):
        self.events = events

    def load(self, sources, max_images, max_side):
        self.events.append(f"images:{max_images}:{max_side}")
        return (RetrievedImage("IMG1", 1, b"png"),)


class FakePrompts:
    def __init__(self, events, messages, *, error=None):
        self.events = events
        self.messages = messages
        self.error = error

    def build(self, question, sources, max_context_chars, images):
        self.events.append(f"prompt:{max_context_chars}:{len(images)}")
        if self.error is not None:
            raise self.error
        return self.messages


class FakeGenerator:
    def __init__(self, events):
        self.events = events
        self.messages = None

    def generate(self, messages):
        self.events.append("generate")
        self.messages = messages
        return "answer"


def answer_request(*, attach_images=True):
    return AnswerRequest(
        SearchRequest("user-1", "question", 2),
        AnswerOptions(3000, attach_images, 3, 2048),
    )


class RagCoreAnswerTest(unittest.TestCase):
    def test_answer_loads_images_and_preserves_multimodal_messages(self):
        events = []
        sources = (
            {"chunk_id": "c-1", "content": "first"},
            {"chunk_id": "c-2", "content": "second"},
        )
        messages = (
            {"role": "system", "content": "system"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "context"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,cG5n",
                            "detail": "high",
                        },
                    },
                ],
            },
        )
        generator = FakeGenerator(events)
        pipeline = AnswerPipeline(
            FakeSearch(events, SearchResult(sources)),
            FakeImages(events),
            FakePrompts(events, messages),
            generator,
        )

        result = pipeline.answer(answer_request())

        self.assertEqual(
            events,
            ["search", "images:3:2048", "prompt:3000:1", "generate"],
        )
        self.assertEqual(generator.messages, messages)
        self.assertEqual(result.answer, "answer")
        self.assertEqual(
            [source["chunk_id"] for source in result.sources],
            ["c-1", "c-2"],
        )

    def test_answer_skips_images_when_disabled(self):
        events = []
        pipeline = AnswerPipeline(
            FakeSearch(events, SearchResult(({"chunk_id": "c-1"},))),
            FakeImages(events),
            FakePrompts(events, ({"role": "user", "content": "question"},)),
            FakeGenerator(events),
        )

        pipeline.answer(answer_request(attach_images=False))

        self.assertEqual(events, ["search", "prompt:3000:0", "generate"])

    def test_empty_search_result_fails_before_answer_dependencies(self):
        events = []
        pipeline = AnswerPipeline(
            FakeSearch(events, SearchResult(())),
            FakeImages(events),
            FakePrompts(events, ()),
            FakeGenerator(events),
        )

        with self.assertRaisesRegex(
            ValueError,
            "질문과 관련된 문서 청크를 찾지 못했습니다.",
        ):
            pipeline.answer(answer_request())

        self.assertEqual(events, ["search"])

    def test_prompt_failure_stops_generator(self):
        events = []
        pipeline = AnswerPipeline(
            FakeSearch(events, SearchResult(({"chunk_id": "c-1"},))),
            FakeImages(events),
            FakePrompts(events, (), error=RuntimeError("prompt failed")),
            FakeGenerator(events),
        )

        with self.assertRaisesRegex(RuntimeError, "prompt failed"):
            pipeline.answer(answer_request(attach_images=False))

        self.assertEqual(events, ["search", "prompt:3000:0"])


if __name__ == "__main__":
    unittest.main()
