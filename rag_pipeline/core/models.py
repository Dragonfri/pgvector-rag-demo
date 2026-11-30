from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping, Sequence, TypeAlias


JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | Mapping[str, "JsonValue"] | tuple["JsonValue", ...]
Metadata: TypeAlias = Mapping[str, JsonValue]


def _freeze_json(value: object) -> JsonValue:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(key): _freeze_json(item) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(
        f"metadata value is not JSON-compatible: {type(value).__name__}"
    )


def freeze_metadata(value: Mapping[str, object] | None) -> Metadata:
    frozen = _freeze_json(value or {})
    if not isinstance(frozen, Mapping):
        raise TypeError("metadata must be a mapping.")
    return frozen


def _metadata_copy(value: Mapping[str, object] | None) -> Metadata:
    return freeze_metadata(value)


def metadata_to_jsonable(metadata: Metadata) -> dict[str, object]:
    def thaw(value: JsonValue) -> object:
        if isinstance(value, Mapping):
            return {str(key): thaw(item) for key, item in value.items()}
        if isinstance(value, tuple):
            return [thaw(item) for item in value]
        return value

    return {str(key): thaw(item) for key, item in metadata.items()}


def _required(name: str, value: str) -> str:
    if not value.strip():
        raise ValueError(f"{name} must not be empty.")
    return value


def _source_copy(
    values: Sequence[Mapping[str, object]],
) -> tuple[Mapping[str, object], ...]:
    return tuple(MappingProxyType(dict(value)) for value in values)


def _positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


@dataclass(frozen=True)
class SourceDocument:
    source_type: str
    source_id: str
    title: str
    filename: str | None
    content_type: str | None
    content: bytes
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        _required("source_type", self.source_type)
        _required("source_id", self.source_id)
        _required("title", self.title)
        object.__setattr__(self, "metadata", _metadata_copy(self.metadata))


@dataclass(frozen=True)
class DocumentElement:
    kind: str
    content: str
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        _required("kind", self.kind)
        object.__setattr__(self, "metadata", _metadata_copy(self.metadata))


@dataclass(frozen=True)
class BinaryAsset:
    filename: str
    content_type: str
    content: bytes
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        _required("filename", self.filename)
        _required("content_type", self.content_type)
        object.__setattr__(self, "metadata", _metadata_copy(self.metadata))


@dataclass(frozen=True)
class ProcessingReport:
    counts: Mapping[str, int] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "counts", MappingProxyType(dict(self.counts)))
        object.__setattr__(self, "warnings", tuple(self.warnings))

    def to_dict(self) -> dict[str, object]:
        return {
            **dict(self.counts),
            "warning_count": len(self.warnings),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class NormalizedDocument:
    source_type: str
    source_id: str
    title: str
    content: str
    content_type: str | None = None
    elements: tuple[DocumentElement, ...] = ()
    assets: tuple[BinaryAsset, ...] = ()
    metadata: Metadata = field(default_factory=dict)
    processing: ProcessingReport = field(default_factory=ProcessingReport)

    def __post_init__(self) -> None:
        _required("source_type", self.source_type)
        _required("source_id", self.source_id)
        _required("title", self.title)
        object.__setattr__(self, "elements", tuple(self.elements))
        object.__setattr__(self, "assets", tuple(self.assets))
        object.__setattr__(self, "metadata", _metadata_copy(self.metadata))


@dataclass(frozen=True)
class ChunkDraft:
    content: str
    embedding_text: str
    chunk_type: str = "text"
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        _required("chunk_type", self.chunk_type)
        object.__setattr__(self, "metadata", _metadata_copy(self.metadata))


@dataclass(frozen=True)
class EmbeddedChunk:
    draft: ChunkDraft
    embedding: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "embedding",
            tuple(float(value) for value in self.embedding),
        )


@dataclass(frozen=True)
class ChunkingOptions:
    size: int
    sentence_overlap: int

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError("chunk size must be positive.")
        if self.sentence_overlap not in {0, 1}:
            raise ValueError("sentence_overlap must be 0 or 1.")


@dataclass(frozen=True)
class IngestionRequest:
    document_id: str
    scope_id: str
    source: SourceDocument
    chunking: ChunkingOptions

    def __post_init__(self) -> None:
        _required("document_id", self.document_id)
        _required("scope_id", self.scope_id)


@dataclass(frozen=True)
class IngestionResult:
    document: Mapping[str, object]
    processing: ProcessingReport

    def __post_init__(self) -> None:
        object.__setattr__(self, "document", MappingProxyType(dict(self.document)))


@dataclass(frozen=True)
class SearchRequest:
    scope_id: str
    query: str
    top_k: int

    def __post_init__(self) -> None:
        _required("scope_id", self.scope_id)
        _required("query", self.query)
        _positive_integer("top_k", self.top_k)


@dataclass(frozen=True)
class SearchResult:
    sources: tuple[Mapping[str, object], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "sources", _source_copy(self.sources))

    def to_list(self) -> list[dict[str, object]]:
        return [dict(source) for source in self.sources]


@dataclass(frozen=True)
class AnswerOptions:
    max_context_chars: int
    attach_images: bool
    max_images: int
    max_image_side: int

    def __post_init__(self) -> None:
        if isinstance(self.max_context_chars, bool) or not isinstance(
            self.max_context_chars, int
        ):
            raise ValueError("max_context_chars must be an integer.")
        if not isinstance(self.attach_images, bool):
            raise ValueError("attach_images must be a boolean.")
        _positive_integer("max_images", self.max_images)
        _positive_integer("max_image_side", self.max_image_side)


@dataclass(frozen=True)
class AnswerRequest:
    search: SearchRequest
    options: AnswerOptions


@dataclass(frozen=True)
class RetrievedImage:
    label: str
    source_number: int
    content: bytes = field(repr=False)
    content_type: str = "image/png"

    def __post_init__(self) -> None:
        _required("label", self.label)
        _positive_integer("source_number", self.source_number)
        _required("content_type", self.content_type)


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    sources: tuple[Mapping[str, object], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "sources", _source_copy(self.sources))

    def to_sources(self) -> list[dict[str, object]]:
        return [dict(source) for source in self.sources]
