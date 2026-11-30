import os
from pathlib import Path
import shutil
import uuid
from typing import Iterable

from rag_pipeline.core.models import BinaryAsset


_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def get_rag_asset_root() -> Path:
    configured = os.getenv("RAG_ASSET_DIR", "data/rag-assets").strip()
    root = Path(configured)
    if not root.is_absolute():
        root = _PROJECT_ROOT / root
    return root.resolve()


def _document_asset_directory(document_id: str, root: Path | None = None) -> Path:
    try:
        normalized_document_id = str(uuid.UUID(document_id))
    except (ValueError, AttributeError) as exc:
        raise ValueError("document_id는 올바른 UUID여야 합니다.") from exc
    return (root or get_rag_asset_root()).resolve() / normalized_document_id


def _validate_asset_filename(filename: str) -> str:
    if not filename or filename in {".", ".."} or Path(filename).name != filename:
        raise ValueError("이미지 파일명이 올바르지 않습니다.")
    return filename


def save_document_assets(
    document_id: str,
    assets: Iterable[BinaryAsset],
    *,
    root: Path | None = None,
) -> list[Path]:
    asset_list = list(assets)
    if not asset_list:
        return []

    filenames = [_validate_asset_filename(asset.filename) for asset in asset_list]
    if len(set(filenames)) != len(filenames):
        raise ValueError("이미지 파일명이 중복되었습니다.")

    document_directory = _document_asset_directory(document_id, root)
    saved_paths: list[Path] = []
    try:
        document_directory.mkdir(parents=True, exist_ok=False)
        for asset, filename in zip(asset_list, filenames, strict=True):
            target = document_directory / filename
            target.write_bytes(asset.content)
            saved_paths.append(target)
    except Exception:
        if document_directory.exists():
            shutil.rmtree(document_directory)
        raise
    return saved_paths


def get_document_asset_path(
    document_id: str,
    filename: str,
    *,
    root: Path | None = None,
) -> Path | None:
    document_directory = _document_asset_directory(document_id, root)
    target = document_directory / _validate_asset_filename(filename)
    if not target.is_file():
        return None
    return target


def delete_document_assets(
    document_id: str,
    *,
    root: Path | None = None,
) -> None:
    document_directory = _document_asset_directory(document_id, root)
    if document_directory.exists():
        shutil.rmtree(document_directory)
