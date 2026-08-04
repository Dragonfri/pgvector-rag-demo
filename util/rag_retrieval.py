import hashlib


def deduplicate_chunks(chunks: list[dict], limit: int) -> list[dict]:
    if limit <= 0:
        return []

    result: list[dict] = []
    seen: set[tuple] = set()
    for chunk in chunks:
        identity = _chunk_identity(chunk)
        if identity in seen:
            continue
        seen.add(identity)
        result.append(chunk)
        if len(result) >= limit:
            break
    return result


def _chunk_identity(chunk: dict) -> tuple:
    structured_fields = ("document_id", "page", "image_index")
    if all(chunk.get(field) is not None for field in structured_fields):
        return ("figure", *(chunk[field] for field in structured_fields))

    content = " ".join(str(chunk.get("content", "") or "").split())
    fingerprint = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return ("content", fingerprint)
