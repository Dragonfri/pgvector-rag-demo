import unittest

from util.rag_captions import (
    CaptionCandidate,
    CaptionTarget,
    TaggedCaption,
    match_captions,
)


class RagCaptionsTest(unittest.TestCase):
    def test_matches_unlabeled_caption_above_or_below_for_both_kinds(self):
        targets = (
            CaptionTarget(("figure", 1), "figure", (50, 100, 250, 220)),
            CaptionTarget(("table", 1), "table", (300, 300, 550, 430)),
        )
        candidates = (
            CaptionCandidate(1, "실험 조건별 정확도 비교", (60, 225, 240, 239)),
            CaptionCandidate(2, "모델별 처리 시간 요약", (310, 280, 540, 294)),
        )

        self.assertEqual(
            match_captions(targets, candidates),
            {
                ("figure", 1): "실험 조건별 정확도 비교",
                ("table", 1): "모델별 처리 시간 요약",
            },
        )

    def test_tagged_caption_wins_over_closer_geometric_candidate(self):
        target = CaptionTarget(("figure", 1), "figure", (50, 100, 250, 220))
        tagged = TaggedCaption(
            "figure",
            "작성자가 지정한 설명",
            (45, 90, 255, 245),
        )
        nearby = CaptionCandidate(1, "가까운 일반 문장", (60, 224, 240, 238))

        self.assertEqual(
            match_captions((target,), (nearby,), (tagged,)),
            {("figure", 1): "작성자가 지정한 설명"},
        )

    def test_rejects_equally_likely_candidates(self):
        target = CaptionTarget(("figure", 1), "figure", (50, 100, 250, 220))
        candidates = (
            CaptionCandidate(1, "위쪽 설명 문장", (60, 82, 240, 96)),
            CaptionCandidate(2, "아래쪽 설명 문장", (60, 224, 240, 238)),
        )

        self.assertEqual(match_captions((target,), candidates), {})

    def test_assigns_one_candidate_to_only_the_higher_scoring_target(self):
        targets = (
            CaptionTarget(("figure", 1), "figure", (50, 100, 250, 200)),
            CaptionTarget(("figure", 2), "figure", (50, 250, 250, 350)),
        )
        candidate = CaptionCandidate(1, "공유될 수 없는 설명", (60, 210, 240, 224))

        self.assertEqual(
            match_captions(targets, (candidate,)),
            {("figure", 1): "공유될 수 없는 설명"},
        )

    def test_matches_consecutive_labeled_figures_in_vertical_reading_order(self):
        targets = (
            CaptionTarget(("figure", 1), "figure", (72, 313, 554, 509)),
            CaptionTarget(("figure", 2), "figure", (72, 50, 554, 250)),
        )
        figure_11 = "Figure 11. " + (
            "Photoelectron transit time distributions from the whole photocathode. " * 3
        )
        figure_12 = "Figure 12. " + ("Incident photoelectron distribution on the MCP input face. " * 5)
        candidates = (
            CaptionCandidate(11, figure_11, (156, 259, 553, 291)),
            CaptionCandidate(12, figure_12, (156, 518, 553, 560)),
        )

        self.assertEqual(
            match_captions(targets, candidates),
            {
                ("figure", 1): " ".join(figure_12.split()),
                ("figure", 2): " ".join(figure_11.split()),
            },
        )


if __name__ == "__main__":
    unittest.main()
