import os

filepath = r'D:\Development\GEMINI_API\app.py'
with open(filepath, 'rb') as f:
    content = f.read()

# Find the _validate_index function and replace it with the full version
# Current pattern:
# def _validate_index():\r\n    """Validate the text-index assets and return status dict.\r\n    Never exposes API keys, env vars or filesystem paths in its output."""\r\n\r\ndef _safe_error_payload

# I need to replace the docstring + the \r\n\r\n before _safe_error_payload
# with the full function including body

# Let me find the exact range
idx = content.find(b'def _validate_index')
# The function ends just before \r\n\r\ndef _safe_error_payload
search_area = content[idx:]
end_marker = b'\\r\\n\\r\\ndef _safe_error_payload'
end_pos = search_area.find(end_marker)
if end_pos >= 0:
    # Replace from def _validate_index to just before the \r\n\r\ndef _safe_error_payload
    old_text = search_area[:end_pos]  # This includes the def and docstring
    # But old_text starts at 'def _validate_index', I need to capture everything up to but not including the \r\n\r\n before _safe_error_payload
    
    # Actually, let me just replace the whole block
    # The block is: def _validate_index()...\r\n    """..."""\r\n\r\n
    # And I want to replace it with the full function
    
    # Find where the docstring ends and the blank lines begin
    doc_end = old_text.find(b'\\r\\n    Never exposes')
    if doc_end >= 0:
        # The old text to replace is from 'def _validate_index' to after the blank lines
        # Actually old_text already includes up to end_marker which is \r\n\r\nbefore _safe_error_payload
        # So old_text = from def _validate_index to the \r\n\r\n
        
        # Let me just get the exact old string
        print('Old text length:', len(old_text))
        print('Old text repr:', repr(old_text[:100]))
        
        # New full function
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
        
        # Replace
        # The old text is from idx to idx + end_pos (which includes the \r\n\r\n before _safe_error_payload)
        # But I need to be careful: old_text currently is from idx to idx+end_pos, which includes 
        # 'def _validate_index():\r\n    """..."""\r\n\r\n
        # And I want to replace it with new_func + \r\n\n (the two blank lines that were there)
        
        # Actually, let me just do a simple string replacement of the specific known pattern
        replacement = new_func + b'\\r\\n\\r\\ndef _safe_error_payload'
        
        # Wait, that's not right either. Let me think...
        # Current: def _validate_index()\r\n    """...\r\n\r\n    (blank line)\r\n    (blank line)\r\n    def _safe_error_payload...
        # I want: def _validate_index()\r\n    """...\r\n    (function body)\r\n    return status\r\n\r\n    (blank line)\r\n    def _safe_error_payload...
        
        # Hmm, the issue is that the original function had just a docstring and then blank lines,
        # and the blank lines were the separation between functions. Now I need the function body
        # to come after the docstring, before the blank lines that separate from _safe_error_payload.
        
        # Let me just try replacing the marker pattern
        marker = b'def _validate_index():\\r\\n    \"\"\"Validate the text-index assets and return status dict.\\r\\n    Never exposes API keys, env vars or filesystem paths in its output.\"\"\"\\r\\n\\r\\n'
        print('Marker found:', marker in content)
        
        # Try a different approach - just replace the function definition line and docstring
        # keeping the separation blank lines
        old_str = b'def _validate_index():\\r\\n    \"\"\"Validate the text-index assets and return status dict.\\r\\n    Never exposes API keys, env vars or filesystem paths in its output.\"\"\"\\r\\n\\r\\n'
        new_str = b'def _validate_index():\\r\\n    \"\"\"Validate the text-index assets and return status dict.\\r\\n    Never exposes API keys, env vars or filesystem paths in its output.\"\"\"\\r\\n        status = \\{\\r\\n'
'
        # This is getting too complicated. Let me just write the entire file using a different approach.
        print('Trying simpler approach...')
        
        # Let me just use the edit tool approach with the exact string
        # But first, let me see what the current file looks like line by line
"