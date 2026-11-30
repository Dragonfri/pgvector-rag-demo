import tempfile
import unittest
from pathlib import Path

from rag_pipeline.adapters.kordoc.errors import KordocDocumentError
from rag_pipeline.adapters.kordoc.loader import KordocDocumentLoader, KordocLimits
from rag_pipeline.core.models import SourceDocument


class RecordingProcess:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.closed = False

    def request(self, payload):
        self.requests.append(payload)
        response = self.responses.pop(0)
        return response(payload) if callable(response) else response

    def close(self):
        self.closed = True


def success_result(**overrides):
    result = {
        "success": True,
        "fileType": "pdf",
        "markdown": "# parsed",
        "blocks": [{"type": "paragraph", "text": "body", "pageNumber": 1}],
        "pageCount": 1,
        "warnings": [],
        "qualitySummary": {"needsOcr": False, "ocrCandidatePages": []},
    }
    result.update(overrides)
    return {"id": 1, "rss": 123, "result": result}


class KordocDocumentLoaderTest(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.limits = KordocLimits(
            max_pages=10,
            max_markdown_bytes=1024,
            max_assets=3,
            max_asset_bytes=32,
            max_total_asset_bytes=64,
        )

    def tearDown(self):
        self.temporary_directory.cleanup()

    def load(self, process, filename="manual.pdf", content=b"%PDF-1.7", content_type="application/pdf"):
        loader = KordocDocumentLoader(process, self.limits, temp_root=self.root)
        return loader.load(
            SourceDocument(
                "document", filename, filename, filename, content_type, content,
                {"department": "AI"},
            ),
            asset_url_prefix="/rags/documents/doc-1/assets",
        )

    def test_regular_pdf_uses_required_options_and_preserves_metadata(self):
        process = RecordingProcess([success_result(warnings=[{"code": "LOW_TEXT", "page": 1}])])

        normalized = self.load(process)

        request = process.requests[0]
        self.assertEqual(
            request["options"],
            {
                "tableFormat": "gfm",
                "removeHeaderFooter": True,
                "dedupeRunningHeaders": True,
                "images": True,
                "ocr": False,
            },
        )
        self.assertEqual(request["transport"]["images"], "files")
        self.assertEqual(normalized.content, "# parsed")
        self.assertEqual(normalized.metadata["detected_format"], "pdf")
        self.assertEqual(normalized.metadata["page_count"], 1)
        self.assertEqual(normalized.metadata["department"], "AI")
        self.assertEqual(normalized.processing.warnings, ("LOW_TEXT: page 1",))
        self.assertEqual(normalized.elements[0].kind, "text")

    def test_scanned_pdf_retries_once_and_image_uses_ocr_immediately(self):
        process = RecordingProcess(
            [
                success_result(
                    qualitySummary={"needsOcr": True, "ocrCandidatePages": [2, 3]}
                ),
                success_result(markdown="# OCR text"),
            ]
        )
        normalized = self.load(process)
        self.assertEqual([request["options"]["ocr"] for request in process.requests], [False, True])
        self.assertEqual(normalized.content, "# OCR text")
        self.assertEqual(normalized.processing.counts["ocr_candidates"], 2)
        self.assertEqual(normalized.processing.counts["ocr_succeeded"], 2)

        image_process = RecordingProcess(
            [success_result(fileType="image", qualitySummary=None)]
        )
        self.load(image_process, "scan.png", b"\x89PNG\r\n\x1a\n", "image/png")
        self.assertTrue(image_process.requests[0]["options"]["ocr"])

    def test_nested_images_are_deduplicated_and_mapped_to_figure(self):
        def response(payload):
            output = Path(payload["transport"]["assetsDir"]) / "request-1"
            output.mkdir()
            (output / "shared.png").write_bytes(b"png")
            top = {
                "filename": "top.png",
                "mimeType": "image/png",
                "dataRef": {"path": "shared.png", "byteLength": 3},
            }
            nested = {**top, "filename": "nested.png"}
            value = success_result(
                markdown="![top](top.png)\n![nested](nested.png)",
                images=[top],
                blocks=[
                    {
                        "type": "table",
                        "pageNumber": 2,
                        "table": {
                            "cells": [[{"blocks": [{"type": "image", "text": "architecture diagram", "imageData": nested}]}]],
                            "captionBlocks": [],
                        },
                    }
                ],
                pageCount=2,
            )
            value["assetsDir"] = str(output)
            return value

        normalized = self.load(RecordingProcess([response]))

        self.assertEqual(len(normalized.assets), 1)
        self.assertEqual(normalized.assets[0].filename, "shared.png")
        self.assertEqual(normalized.assets[0].metadata["page"], 2)
        self.assertEqual(normalized.processing.counts["assets_extracted"], 1)
        figures = [element for element in normalized.elements if element.kind == "figure"]
        self.assertEqual(len(figures), 1)
        self.assertEqual(figures[0].metadata["asset_filename"], "shared.png")
        self.assertEqual(figures[0].metadata["image_index"], 1)
        self.assertEqual(figures[0].content, "architecture diagram")
        self.assertIn("/rags/documents/doc-1/assets/shared.png", normalized.content)

    def test_table_cells_become_gfm_element_in_source_order(self):
        process = RecordingProcess(
            [
                success_result(
                    blocks=[
                        {"type": "paragraph", "text": "before", "pageNumber": 1},
                        {
                            "type": "table",
                            "pageNumber": 1,
                            "table": {
                                "rows": 2,
                                "cols": 2,
                                "hasHeader": True,
                                "caption": "Results",
                                "cells": [
                                    [
                                        {"text": "Name", "colSpan": 1, "rowSpan": 1},
                                        {"text": "Score", "colSpan": 1, "rowSpan": 1},
                                    ],
                                    [
                                        {"text": "A", "colSpan": 1, "rowSpan": 1},
                                        {"text": "95", "colSpan": 1, "rowSpan": 1},
                                    ],
                                ],
                            },
                        },
                        {"type": "paragraph", "text": "after", "pageNumber": 1},
                    ]
                )
            ]
        )

        normalized = self.load(process)

        self.assertEqual([element.kind for element in normalized.elements], ["text", "table", "text"])
        self.assertEqual(
            normalized.elements[1].content,
            "| Name | Score |\n| --- | --- |\n| A | 95 |",
        )
        self.assertEqual(normalized.elements[1].metadata["caption"], "Results")

    def test_rejects_format_mismatch_unsafe_assets_and_limits(self):
        def unsafe_name(payload):
            output = Path(payload["transport"]["assetsDir"]) / "request-1"
            output.mkdir()
            value = success_result(
                images=[{
                    "filename": "x.png", "mimeType": "image/png",
                    "dataRef": {"path": "../x.png", "byteLength": 1},
                }]
            )
            value["assetsDir"] = str(output)
            return value

        def escaped_output_directory(payload):
            requested = Path(payload["transport"]["assetsDir"])
            output = requested.parent / "outside-assets"
            output.mkdir()
            (output / "x.png").write_bytes(b"x")
            value = success_result(
                images=[{
                    "filename": "x.png", "mimeType": "image/png",
                    "dataRef": {"path": "x.png", "byteLength": 1},
                }]
            )
            value["assetsDir"] = str(output)
            return value

        cases = (
            success_result(fileType="docx"),
            success_result(pageCount=11),
            success_result(markdown="x" * 1025),
            success_result(markdown="", blocks=[], images=[]),
            unsafe_name,
            escaped_output_directory,
        )
        for response in cases:
            with self.subTest(response=response):
                with self.assertRaises(KordocDocumentError):
                    self.load(RecordingProcess([response]))

    def test_failure_details_are_not_exposed_and_close_is_forwarded(self):
        process = RecordingProcess(
            [{"id": 1, "result": {"success": False, "code": "CORRUPTED", "error": "secret"}}]
        )
        loader = KordocDocumentLoader(process, self.limits, temp_root=self.root)
        with self.assertRaises(KordocDocumentError) as caught:
            loader.load(
                SourceDocument("document", "x.pdf", "x", "x.pdf", "application/pdf", b"%PDF"),
                asset_url_prefix="/assets",
            )
        self.assertNotIn("secret", str(caught.exception))
        loader.close()
        self.assertTrue(process.closed)


if __name__ == "__main__":
    unittest.main()
