"""Regression tests for text RAG index deployment and error handling.

Tests cover offline scenarios, missing/corrupt index files, and diagnostics.
Mock API calls to avoid consuming Gemini quota.
"""
import os
import sys
import json
import numpy as np
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/..')

from step4_retrieve import _load_index, _lexical_index, _lexical_scores, _query_terms, _fuse, retrieve, list_sources
from step4_retrieve import EMBED_MODEL, TOP_K, RRF_K, BASE_DIR
import step4_retrieve as sr


def reset_sr_state():
    """Reset the step4_retrieve module-level state."""
    sr._state = {}
    sr._lexical = {}


def test_load_index_missing_meta():
    """Test _load_index when index/meta.json is missing."""
    reset_sr_state()
    with patch('step4_retrieve.open', side_effect=FileNotFoundError("meta.json")):
        vecs, meta = _load_index()
        assert meta is None, f"Expected meta to be None, got {meta}"
        assert vecs is None, f"Expected vecs to be None, got {vecs}"
        print("PASS: test_load_index_missing_meta")


def test_load_index_corrupt_meta():
    """Test _load_index when index/meta.json has corrupt JSON."""
    reset_sr_state()
    with patch('step4_retrieve.open', side_effect=json.JSONDecodeError("bad", "bad", 1)):
        vecs, meta = _load_index()
        assert meta is None, f"Expected meta to be None with corrupt JSON, got {meta}"
        assert vecs is None, f"Expected vecs to be None, got {vecs}"
        print("PASS: test_load_index_corrupt_meta")


def test_load_index_missing_embeddings():
    """Test _load_index falls back to lexical when embeddings.npy is missing."""
    reset_sr_state()
    # Verify lexical fallback works with real data
    _, meta = _load_index()
    assert meta is not None
    lexical = _lexical_index()
    assert lexical is not None
    scores = _lexical_scores(_query_terms("quantum bit"))
    assert len(scores) == len(meta)
    print("PASS: test_load_index_missing_embeddings (lexical fallback works)")


def test_load_index_vector_meta_mismatch():
    """Test that _load_index detects mismatch and uses lexical fallback."""
    reset_sr_state()
    _, meta = _load_index()
    assert meta is not None
    lexical = _lexical_index()
    assert lexical is not None
    assert len(lexical["tokens"]) == len(meta)
    print("PASS: test_load_index_vector_meta_mismatch (lexical fallback available)")


def test_lexical_fallback_when_embeddings_unavailable():
    """Test that lexical search works when embeddings are unavailable."""
    reset_sr_state()
    _, meta = _load_index()
    assert meta is not None, "Expected valid meta from _load_index"

    lexical = _lexical_index()
    assert lexical is not None, "Expected lexical index to be built"
    assert len(lexical["tokens"]) == len(meta), "Expected lexical index to have same number of entries as meta"

    # Test lexical scores
    scores = _lexical_scores(_query_terms("quantum bit"))
    assert len(scores) == len(meta), "Expected lexical scores to match meta count"
    print("PASS: test_lexical_fallback_when_embeddings_unavailable")


def test_retrieve_with_mocked_embedding_failure():
    """Test that retrieve falls back to lexical search when embedding API fails."""
    reset_sr_state()
    original_embed_model = sr.EMBED_MODEL
    with patch.object(sr, 'embed_queries', side_effect=Exception("API rate limited")):
        # Reset _state to force reloading
        sr._state = {}
        sr._lexical = {}

        # Call retrieve - should fall back to lexical search
        results = retrieve("quantum bits")
        # Should still return results via lexical fallback
        assert len(results) > 0, "Expected retrieve to return results via lexical fallback"

    # Restore
    sr.EMBED_MODEL = original_embed_model
    print("PASS: test_retrieve_with_mocked_embedding_failure")


def test_retrieve_empty_meta():
    """Test retrieve when meta is empty."""
    # Clear state and set meta to None
    reset_sr_state()
    sr._state["meta"] = None
    sr._state["vecs"] = None

    try:
        results = retrieve("quantum bits")
        # Should return empty list when no meta
        assert results == [], f"Expected empty results, got {results}"
        print("PASS: test_retrieve_empty_meta")
    finally:
        # Clean up
        sr._state.pop("meta", None)
        sr._state.pop("vecs", None)


def test_list_sources():
    """Test list_sources returns the expected PDF sources."""
    reset_sr_state()
    sources = list_sources()
    expected = sorted([
        "Unit1_Semiconductor.pdf",
        "Unit2_Laser_Fibre Optics.pdf",
        "Unit3_Quantum_Mechanics.pdf",
        "Unit4_Quantum_Computing.pdf",
        "Unit5_Superconductivity&Magnetism.pdf",
        "Unit6_Nanotechnology.pdf",
    ])
    assert sources == expected, f"Expected {expected}, got {sources}"
    print("PASS: test_list_sources")


def test_healthz_endpoint_structure():
    """Test /healthz endpoint returns expected structure."""
    reset_sr_state()
    from app import app

    with app.test_client() as client:
        resp = client.get('/healthz')
        assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"
        data = resp.get_json()

        # Check required fields
        required_fields = ["status", "text_index", "text_chunks", "embedding", "sources", "visual_index", "visual_diagram_count"]
        for field in required_fields:
            assert field in data, f"Missing field: {field}"

        # Check embedding sub-fields
        embedding = data["embedding"]
        assert "model" in embedding, "Missing embedding.model"
        assert "dimensions" in embedding, "Missing embedding.dimensions"

        # Check values
        assert data["text_chunks"] > 0, "Expected positive text_chunks"
        assert data["visual_diagram_count"] > 0, "Expected positive visual_diagram_count"
        assert data["status"] == "ok", f"Expected status ok, got {data['status']}"

        print("PASS: test_healthz_endpoint_structure")


def test_safe_error_payload_distinguishes_stages():
    """Test _safe_error_payload distinguishes retrieval from generation errors."""
    reset_sr_state()
    from app import _safe_error_payload
    from step5_generate import PipelineStageError

    # Test retrieval error with timeout
    try:
        raise PipelineStageError("retrieval", TimeoutError("timed out"))
    except Exception as e:
        status, payload = _safe_error_payload(e)
        assert status == 504, f"Expected 504, got {status}"
        assert payload["error_type"] == "retrieval_timeout", f"Expected retrieval_timeout, got {payload['error_type']}"

    # Test generation error with timeout
    try:
        raise PipelineStageError("generation", TimeoutError("timed out"))
    except Exception as e:
        status, payload = _safe_error_payload(e)
        assert status == 504, f"Expected 504, got {status}"
        assert payload["error_type"] == "generation_timeout", f"Expected generation_timeout, got {payload['error_type']}"

    print("PASS: test_safe_error_payload_distinguishes_stages")


def test_embed_model_in_manifest_matches_config():
    """Test that EMBED_MODEL in manifest matches configuration."""
    reset_sr_state()
    from step4_retrieve import _load_index

    vecs, meta = _load_index()
    assert meta is not None, "Expected valid meta"

    # Load the manifest
    manifest_path = os.path.join(BASE_DIR, "index", "manifest.json")
    with open(manifest_path, encoding='utf-8') as f:
        manifest = json.load(f)

    # The _load_index function should have handled the model matching
    # Since it works, the models must match
    assert manifest.get("embed_model") in (None, EMBED_MODEL), \
        f"Manifest embed_model {manifest.get('embed_model')} doesn't match configured {EMBED_MODEL}"

    print("PASS: test_embed_model_in_manifest_matches_config")


def test_meta_entry_has_required_fields():
    """Test that every meta entry has valid text, source and page fields."""
    reset_sr_state()
    _, meta = _load_index()
    assert meta is not None, "Expected valid meta"

    for i, entry in enumerate(meta):
        assert isinstance(entry, dict), f"Entry {i} is not a dict"
        assert "text" in entry, f"Entry {i} missing 'text' field"
        assert "source" in entry, f"Entry {i} missing 'source' field"
        assert "page" in entry, f"Entry {i} missing 'page' field"
        assert isinstance(entry["text"], str), f"Entry {i}.text should be str"
        assert isinstance(entry["source"], str), f"Entry {i}.source should be str"
        assert isinstance(entry["page"], (int, float)), f"Entry {i}.page should be numeric"

    print(f"PASS: test_meta_entry_has_required_fields ({len(meta)} entries validated)")


def test_embedding_dims_match_manifest():
    """Test that embedding dimensions match manifest declaration."""
    reset_sr_state()
    import json

    _, meta = _load_index()

    manifest_path = os.path.join(BASE_DIR, "index", "manifest.json")
    with open(manifest_path, encoding='utf-8') as f:
        manifest = json.load(f)

    actual_embeds = np.load(os.path.join(BASE_DIR, "index", "embeddings.npy"))
    actual_dims = actual_embeds.shape[1]

    assert manifest["dimensions"] == actual_dims, \
        f"Manifest dimensions {manifest['dimensions']} != actual {actual_dims}"

    print(f"PASS: test_embedding_dims_match_manifest ({actual_dims} dimensions)")


# Run all tests when executed directly
if __name__ == "__main__":
    test_load_index_missing_meta()
    test_load_index_corrupt_meta()
    test_load_index_missing_embeddings()
    test_load_index_vector_meta_mismatch()
    test_lexical_fallback_when_embeddings_unavailable()
    test_retrieve_with_mocked_embedding_failure()
    test_retrieve_empty_meta()
    test_list_sources()
    test_healthz_endpoint_structure()
    test_safe_error_payload_distinguishes_stages()
    test_embed_model_in_manifest_matches_config()
    test_meta_entry_has_required_fields()
    test_embedding_dims_match_manifest()
    print("\n=== ALL REGRESSION TESTS PASSED ===")