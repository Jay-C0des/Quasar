"""Offline integration tests for visual crop -> persistent-index handoff."""

import json
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

import visual_index as vi


@pytest.fixture
def isolated_index(tmp_path, monkeypatch):
    index_root = tmp_path / "visual_index"
    images = index_root / "images"
    crop_root = index_root / ".crop_staging"
    commit_root = index_root / ".commit_staging"
    index_root.mkdir()
    monkeypatch.setattr(vi, "VISUAL_INDEX_DIR", str(index_root))
    monkeypatch.setattr(vi, "IMAGES_DIR", str(images))
    monkeypatch.setattr(vi, "META_PATH", str(index_root / "visual_meta.json"))
    monkeypatch.setattr(vi, "EMBEDDINGS_PATH", str(index_root / "embeddings.npy"))
    monkeypatch.setattr(vi, "MANIFEST_PATH", str(index_root / "manifest.json"))
    monkeypatch.setattr(vi, "CROP_STAGING_DIR", str(crop_root))
    monkeypatch.setattr(vi, "COMMIT_STAGING_DIR", str(commit_root))
    monkeypatch.setattr(vi, "STAGING_DIR", str(commit_root))
    return {
        "root": index_root,
        "images": images,
        "crop_root": crop_root,
        "crop_images": crop_root / "run_test" / "images",
        "commit_root": commit_root,
    }


def _diagram(image_name: str, diagram_id: str = "diagram-1", source: str = "Unit4.pdf"):
    return {
        "id": diagram_id,
        "source": source,
        "page": 15,
        "description": "Bloch sphere",
        "keywords": ["bloch", "qubit"],
        "topics": ["quantum computing"],
        "image": image_name,
        "width": 320,
        "height": 240,
    }


def _manifest(count: int, source: str = "Unit4.pdf"):
    return {
        "embed_model": "test-embedding-model",
        "diagrams": count,
        "sources": [source],
        "fingerprints": {source: "test-fingerprint"},
        "built_at": "2026-12-02T00:00:00Z",
    }


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
    )


# Valid 1x1 RGBA PNG generated with the Python standard library; no Pillow or
# other image dependency is needed by this test.
_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n"
    + _png_chunk(b"IHDR", struct.pack(">2I5B", 1, 1, 8, 6, 0, 0, 0))
    + _png_chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00\xff"))
    + _png_chunk(b"IEND", b"")
)


def _write_crop(path: Path, payload: bytes = _TINY_PNG):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def test_find_image_path_uses_direct_crop_images_directory(isolated_index):
    image_name = "bloch.png"
    crop_file = isolated_index["crop_images"] / image_name
    _write_crop(crop_file)

    found = vi._find_image_path(image_name, str(isolated_index["crop_images"]))

    assert found == str(crop_file)
    assert Path(found).is_file()


def test_commit_copies_crop_and_does_not_delete_crop_before_success(isolated_index):
    image_name = "bloch.png"
    crop_file = isolated_index["crop_images"] / image_name
    _write_crop(crop_file, _TINY_PNG)
    diagrams = [_diagram(image_name)]
    embeddings = np.asarray([[0.25, 0.75]], dtype=np.float32)

    ok, message = vi.commit_visual_index(
        diagrams, embeddings, _manifest(1), crop_images_dir=str(isolated_index["crop_images"])
    )

    assert ok, message
    assert (isolated_index["images"] / image_name).read_bytes() == _TINY_PNG
    # commit_visual_index must not own or remove crop staging; the builder
    # removes its unique run directory only after this function succeeds.
    assert crop_file.read_bytes() == _TINY_PNG
    saved_meta = json.loads((isolated_index["root"] / "visual_meta.json").read_text())
    saved_vectors = np.load(isolated_index["root"] / "embeddings.npy")
    saved_manifest = json.loads((isolated_index["root"] / "manifest.json").read_text())
    assert len(saved_meta) == saved_vectors.shape[0] == saved_manifest["diagrams"] == 1
    assert not list(isolated_index["commit_root"].glob("txn_*"))


def test_commit_reuses_unchanged_live_images(isolated_index):
    old_name = "unit3-existing.png"
    new_name = "unit4-new.png"
    isolated_index["images"].mkdir(parents=True)
    (isolated_index["images"] / old_name).write_bytes(b"existing-live-image")
    new_crop = isolated_index["crop_images"] / new_name
    _write_crop(new_crop, b"new-crop-image")
    diagrams = [
        _diagram(old_name, "old-diagram", "Unit3.pdf"),
        _diagram(new_name, "new-diagram", "Unit4.pdf"),
    ]
    embeddings = np.asarray([[1.0, 0.1], [0.1, 1.0]], dtype=np.float32)
    manifest = {
        "embed_model": "test-embedding-model",
        "diagrams": 2,
        "sources": ["Unit3.pdf", "Unit4.pdf"],
        "fingerprints": {"Unit3.pdf": "old", "Unit4.pdf": "new"},
        "built_at": "2026-12-02T00:00:00Z",
    }

    ok, message = vi.commit_visual_index(
        diagrams, embeddings, manifest, crop_images_dir=str(isolated_index["crop_images"])
    )

    assert ok, message
    assert (isolated_index["images"] / old_name).read_bytes() == b"existing-live-image"
    assert (isolated_index["images"] / new_name).read_bytes() == b"new-crop-image"
    assert len(np.load(isolated_index["root"] / "embeddings.npy")) == 2


def test_failed_install_restores_previous_index(isolated_index, monkeypatch):
    old_name = "old.png"
    old_crop_dir = isolated_index["root"] / "initial-crops"
    _write_crop(old_crop_dir / old_name, b"old-image")
    old_diagrams = [_diagram(old_name, "old-id", "Unit3.pdf")]
    old_vectors = np.asarray([[1.0, 0.0]], dtype=np.float32)
    old_manifest = _manifest(1, "Unit3.pdf")
    ok, message = vi.commit_visual_index(
        old_diagrams, old_vectors, old_manifest, crop_images_dir=str(old_crop_dir)
    )
    assert ok, message

    before_meta = (isolated_index["root"] / "visual_meta.json").read_bytes()
    before_manifest = (isolated_index["root"] / "manifest.json").read_bytes()
    before_vectors = (isolated_index["root"] / "embeddings.npy").read_bytes()

    new_name = "new.png"
    new_crop_dir = isolated_index["root"] / "new-crops"
    _write_crop(new_crop_dir / new_name, b"new-image")
    real_replace = vi.os.replace
    triggered = {"value": False}
    meta_path = str(isolated_index["root"] / "visual_meta.json")

    def fail_once_on_meta_install(src, dst):
        if str(dst) == meta_path and not triggered["value"]:
            triggered["value"] = True
            raise OSError("simulated metadata install failure")
        return real_replace(src, dst)

    monkeypatch.setattr(vi.os, "replace", fail_once_on_meta_install)
    result, failure_message = vi.commit_visual_index(
        [_diagram(new_name, "new-id", "Unit4.pdf")],
        np.asarray([[0.0, 1.0]], dtype=np.float32),
        _manifest(1, "Unit4.pdf"),
        crop_images_dir=str(new_crop_dir),
    )

    assert not result
    assert "simulated metadata install failure" in failure_message
    assert (isolated_index["root"] / "visual_meta.json").read_bytes() == before_meta
    assert (isolated_index["root"] / "manifest.json").read_bytes() == before_manifest
    assert (isolated_index["root"] / "embeddings.npy").read_bytes() == before_vectors
    assert (isolated_index["images"] / old_name).read_bytes() == b"old-image"
    assert not (isolated_index["images"] / new_name).exists()
    assert (new_crop_dir / new_name).read_bytes() == b"new-image"


def test_embedding_row_mismatch_aborts_without_touching_existing_index(isolated_index):
    old_name = "old.png"
    old_crop_dir = isolated_index["root"] / "old-crops"
    _write_crop(old_crop_dir / old_name, b"old-image")
    ok, message = vi.commit_visual_index(
        [_diagram(old_name)], np.asarray([[1.0, 0.0]], dtype=np.float32), _manifest(1),
        crop_images_dir=str(old_crop_dir),
    )
    assert ok, message
    before_meta = (isolated_index["root"] / "visual_meta.json").read_bytes()

    new_name = "new.png"
    new_crop_dir = isolated_index["root"] / "new-crops"
    _write_crop(new_crop_dir / new_name, b"new-image")
    result, failure_message = vi.commit_visual_index(
        [_diagram(new_name)], np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        _manifest(1), crop_images_dir=str(new_crop_dir),
    )

    assert not result
    assert "embedding rows" in failure_message
    assert (isolated_index["root"] / "visual_meta.json").read_bytes() == before_meta
    assert (isolated_index["images"] / old_name).read_bytes() == b"old-image"
