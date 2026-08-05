from dataclasses import dataclass
import re


BBox = tuple[float, float, float, float]
CaptionKey = tuple[str, int]

MAX_VERTICAL_GAP = 48.0
MIN_HORIZONTAL_OVERLAP = 0.5
MAX_CAPTION_CHARS = 500
MIN_CAPTION_SCORE = 70.0
AMBIGUITY_MARGIN = 10.0

_FIGURE_LABEL_PATTERN = re.compile(r"(?:\bfig(?:ure)?\.?|그림|도)\s*\d*", re.IGNORECASE)
_TABLE_LABEL_PATTERN = re.compile(r"(?:\btable|표)\s*\d*", re.IGNORECASE)


@dataclass(frozen=True)
class CaptionTarget:
    key: CaptionKey
    kind: str
    bbox: BBox


@dataclass(frozen=True)
class CaptionCandidate:
    key: int
    text: str
    bbox: BBox


@dataclass(frozen=True)
class TaggedCaption:
    kind: str
    text: str
    parent_bbox: BBox


def match_captions(
    targets: tuple[CaptionTarget, ...],
    candidates: tuple[CaptionCandidate, ...],
    tagged: tuple[TaggedCaption, ...] = (),
) -> dict[CaptionKey, str]:
    matches = _match_tagged_captions(targets, tagged)
    unmatched_targets = tuple(target for target in targets if target.key not in matches)
    matches.update(_match_geometric_captions(unmatched_targets, candidates))
    return matches


def _match_tagged_captions(
    targets: tuple[CaptionTarget, ...],
    tagged: tuple[TaggedCaption, ...],
) -> dict[CaptionKey, str]:
    matches: dict[CaptionKey, str] = {}
    for caption in tagged:
        text = _normalize_text(caption.text)
        if not text:
            continue
        eligible = [
            target
            for target in targets
            if target.kind == caption.kind
            and _covered_area_ratio(target.bbox, caption.parent_bbox) >= 0.5
        ]
        if len(eligible) == 1 and eligible[0].key not in matches:
            matches[eligible[0].key] = text
    return matches


def _match_geometric_captions(
    targets: tuple[CaptionTarget, ...],
    candidates: tuple[CaptionCandidate, ...],
) -> dict[CaptionKey, str]:
    proposals: list[tuple[float, CaptionTarget, CaptionCandidate, str]] = []
    for target in targets:
        ranked: list[tuple[float, CaptionCandidate, str]] = []
        for candidate in candidates:
            text = _normalize_text(candidate.text)
            score = _caption_score(target, candidate, text)
            if score is not None and score >= MIN_CAPTION_SCORE:
                ranked.append((score, candidate, text))
        ranked.sort(key=lambda item: item[0], reverse=True)
        if not ranked:
            continue
        if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < AMBIGUITY_MARGIN:
            continue
        score, candidate, text = ranked[0]
        proposals.append((score, target, candidate, text))

    by_candidate: dict[int, list[tuple[float, CaptionTarget, str]]] = {}
    for score, target, candidate, text in proposals:
        by_candidate.setdefault(candidate.key, []).append((score, target, text))

    matches: dict[CaptionKey, str] = {}
    for candidate_proposals in by_candidate.values():
        candidate_proposals.sort(key=lambda item: item[0], reverse=True)
        if (
            len(candidate_proposals) > 1
            and candidate_proposals[0][0] == candidate_proposals[1][0]
        ):
            continue
        _, target, text = candidate_proposals[0]
        matches[target.key] = text
    return matches


def _caption_score(
    target: CaptionTarget,
    candidate: CaptionCandidate,
    text: str,
) -> float | None:
    if not text or len(text) > MAX_CAPTION_CHARS:
        return None
    gap = _vertical_gap(target.bbox, candidate.bbox)
    if gap is None or gap > MAX_VERTICAL_GAP:
        return None
    overlap = _horizontal_overlap_ratio(target.bbox, candidate.bbox)
    if overlap < MIN_HORIZONTAL_OVERLAP:
        return None

    score = overlap * 50.0 + (1.0 - gap / MAX_VERTICAL_GAP) * 40.0
    if len(text) <= 240:
        score += 10.0
    pattern = _FIGURE_LABEL_PATTERN if target.kind == "figure" else _TABLE_LABEL_PATTERN
    if pattern.search(text):
        score += 20.0
    return score


def _normalize_text(text: str) -> str:
    return " ".join(str(text or "").split())


def _vertical_gap(target: BBox, candidate: BBox) -> float | None:
    if candidate[3] <= target[1]:
        return target[1] - candidate[3]
    if candidate[1] >= target[3]:
        return candidate[1] - target[3]
    return None


def _horizontal_overlap_ratio(first: BBox, second: BBox) -> float:
    overlap = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    narrower_width = min(max(0.0, first[2] - first[0]), max(0.0, second[2] - second[0]))
    return overlap / narrower_width if narrower_width else 0.0


def _covered_area_ratio(target: BBox, container: BBox) -> float:
    overlap_width = max(0.0, min(target[2], container[2]) - max(target[0], container[0]))
    overlap_height = max(0.0, min(target[3], container[3]) - max(target[1], container[1]))
    target_area = max(0.0, target[2] - target[0]) * max(0.0, target[3] - target[1])
    return overlap_width * overlap_height / target_area if target_area else 0.0
