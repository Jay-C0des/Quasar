import os
import re

filepath = r'D:\Development\GEMINI_API\app.py'
with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

# The _validate_index function is currently just a docstring - need to replace it
# with the full function. Let me find it and replace the whole thing.

# First, let me find where the function starts and ends
# The function starts at 'def _validate_index()' and ends at the start of the next function
# Currently it's just: def _validate_index():\r\n    """Validate..."""\r\n\r\ndef _safe_error_payload

# I need to replace the incomplete function with the full one
# Let me find the full pattern and replace it

old_func = b'def _validate_index():\r\n    """Validate the text-index assets and return status dict.\r\n    Never exposes API keys, env vars or filesystem paths in its output."""\r\n'

new_func = b'''def _validate_index():
    """Validate the text-index assets and return status dict.
    Never exposes API keys, env vars or filesystem paths in its output."""
    
    status = {
        "text_index": "unavailable",
        "text_chunks": 0,
        "embedding_dimensions": None,
        "embed_model": None,
        "sources": [],
        "visual_index": "unavailable",
        "visual_diagram_count": 0,
    }
    
    meta = None
    vecs = None
    manifest = {}
    
    meta_path = os.path.join(BASE_DIR, "index", "meta.json")
    vec_path = os.path.join(BASE_DIR, "index", "embeddings.npy")
    manifest_path = os.path.join(BASE_DIR, "index", "manifest.json")
    
    # Check meta.json
    if os.path.exists(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            if isinstance(meta, list) and len(meta) > 0:
                valid = True
                for i, entry in enumerate(meta):
                    if not isinstance(entry, dict):
                        valid = False
                        break
                    if "text" not in entry or "source" not in entry or "page" not in entry:
                        valid = False
                        break
                if valid:
                    status["text_index"] = "ok"
                    status["text_chunks"] = len(meta)
                else:
                    status["text_index"] = "corrupt:invalid_entry"
            else:
                status["text_index"] = "corrupt:not_list_or_empty"
        except json.JSONDecodeError:
            status["text_index"] = "corrupt:invalid_json"
        except Exception as exc:
            status["text_index"] = "error:" + type(exc).__name__
    else:
        status["text_index"] = "missing"
    
    # Check embeddings.npy and manifest consistency
    if meta is not None and isinstance(meta, list) and len(meta) > 0:
        if os.path.exists(vec_path):
            try:
                import numpy as np
                vecs = np.load(vec_path).astype(np.float32)
                if vecs.shape[0] == len(meta):
                    status["embedding_dimensions"] = vecs.shape[1] if vecs.ndim == 2 else None
                else:
                    status["embedding_dimensions"] = "mismatch:" + str(vecs.shape[0]) + "vs" + str(len(meta))
            except Exception:
                status["embedding_dimensions"] = "load_failed"
                vecs = None
        else:
            status["embedding_dimensions"] = "file_missing"
        
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, encoding="utf-8") as f:
                    manifest = json.load(f)
                if "embed_model" in manifest:
                    status["embed_model"] = manifest["embed_model"]
                if "dimensions" in manifest:
                    if vecs is not None and vecs.shape[1] == manifest["dimensions"]:
                        pass
                    elif vecs is not None:
                        status["embedding_dimensions"] = "mismatch:" + str(vecs.shape[1]) + "vs" + str(manifest["dimensions"])
                    elif not status.get("embedding_dimensions", "").startswith("mismatch"):
                        status["embedding_dimensions"] = "dimensions_unknown"
            except Exception:
                manifest = {}
        if "sources" in manifest and isinstance(manifest["sources"], list):
            status["sources"] = manifest["sources"]
    
    # Visual-index validation
    visual_meta = None
    visual_manifest = {}
    visual_meta_path = os.path.join(BASE_DIR, "visual_index", "visual_meta.json")
    visual_manifest_path = os.path.join(BASE_DIR, "visual_index", "manifest.json")
    
    if os.path.exists(visual_meta_path):
        try:
            with open(visual_meta_path, encoding="utf-8") as f:
                visual_meta = json.load(f)
            if isinstance(visual_meta, list):
                status["visual_index"] = "ok"
                status["visual_diagram_count"] = len(visual_meta)
        except Exception:
            status["visual_index"] = "corrupt"
    
    if os.path.exists(visual_manifest_path):
        try:
            with open(visual_manifest_path, encoding="utf-8") as f:
                visual_manifest = json.load(f)
            if "diagrams" in visual_manifest:
                if status["visual_diagram_count"] == 0 and isinstance(visual_meta, list):
                    status["visual_diagram_count"] = len(visual_meta)
        except Exception:
            pass
    
    return status'''

if old_func in content:
    new_content = content.replace(old_func, new_func, 1)
    with open(filepath, 'wb') as f:
        f.write(new_content)
    print('Replaced _validate_index function with full version')
else:
    print('Old _validate_func pattern not found')
    # Debug: print what we have
    idx = content.find(b'def _validate_index')
    if idx >= 0:
        print('Found at:', idx)
        print('Context:', content[idx:idx+200])