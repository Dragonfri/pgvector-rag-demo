import unittest

from util.rag_text import extract_text, split_text


class RagTextTest(unittest.TestCase):
    def test_extract_text_accepts_txt(self):
        text = extract_text("sample.txt", "text/plain", "hello rag".encode("utf-8"))
        self.assertEqual(text, "hello rag")

    def test_extract_text_rejects_csv_even_when_content_type_is_text_plain(self):
        with self.assertRaises(ValueError) as ctx:
            extract_text("sample.csv", "text/plain", b"a,b")
        self.assertIn("지원하지 않는 파일 형식", str(ctx.exception))

    def test_extract_text_rejects_pdf_for_first_demo(self):
        with self.assertRaises(ValueError) as ctx:
            extract_text("sample.pdf", "application/pdf", b"%PDF")
        self.assertIn("지원하지 않는 파일 형식", str(ctx.exception))

    def test_split_text_uses_overlap(self):
        chunks = split_text("abcdefghij", chunk_size=4, overlap=1)
        self.assertEqual(chunks, ["abcd", "defg", "ghij"])

    def test_split_text_rejects_invalid_overlap(self):
        with self.assertRaises(ValueError):
            split_text("abc", chunk_size=3, overlap=3)


if __name__ == "__main__":
    unittest.main()
