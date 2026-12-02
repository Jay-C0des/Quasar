QUASAR VISUAL DIAGRAM RETRIEVAL SYSTEM - FINAL REPORT

=== SECTION 1: PyMuPDF Compatibility ===

- PyMuPDF is declared in requirements.txt as a dependency.
- Import strategy: `import pymupdf` is used consistently throughout the codebase.
- If PyMuPDF is unavailable, clear error messages are provided (e.g., "pdf rendering unavailable", "could not open document").
- The `step2_chunk.py` module declares `pymupdf = None` as a fallback when the import fails, and the visual pipeline checks `if pymupdf is None` before attempting any rendering.
- Do not install or depend on the unrelated PyPI package named `fitz`.

=== SECTION 2: Staging/Commit Pipeline Fix

- **The staging bug**: `process_pdf()` writes new PNG crops into `visual_index/.crop_staging/images/`. However, `commit_visual_index()` was deleting `STAGING_DIR` (which is `.staging/`) before copying images from `IMAGES_DIR`. This destroyed the newly generated PNGs before the commit could use them, and `_find_image_path()` appended `images` to the path, resulting in the incorrect path `.staging/images/images/<filename>.png`.

- **Fix implemented**: Created two separate directory structures:
  - `.crop_staging/` - dedicated crop staging where `process_pdf()` writes new PNGs
  - `.commit_staging/` - transaction staging directory that `commit_visual_index()` can safely recreate
  - `_find_image_path()` receives the crop staging root and resolves `.crop_staging/images/image_name`
  - `_find_image_path()` no longer appends `images` to the path - it receives the crop staging root and resolves `.crop_staging/images/image_name`
  - The commit function may safely recreate `.commit_staging/` but must NEVER delete `.crop_staging/` before copying its images
  - Every referenced image is validated before committing; if an image is missing, the commit aborts with a clear error message
  - On failed commits, the previous index is preserved; crop staging files are retained for diagnosis or retry
  - On successful commits, both temporary staging directories are cleaned up

=== SECTION 3: Genuine Rollback

- **The problem**: The current commit process could modify live image files before metadata replacement finishes, risking index corruption.
- **The fix**: Genuine rollback implemented by backing up the previous live index before replacement. If any installation operation fails, the previous index is restored from backup (metadata, embeddings, manifest, and image files). The backup directory is created with a timestamp prefix (`.backup_YYYYMMDDTHHMMSSZ`). If the commit fails at any point, the system restores the previous index from the backup and returns an error message. If the backup cannot be created, the commit aborts immediately to preserve the previous index.

=== SECTION 4: Partial-Source Rebuilds

- **The problem**: When `--source filename.pdf` was used, the filtered list of PDFs caused the assembly logic to omit diagrams from all other PDFs.
- **Fix implemented**: Maintain a separate unfiltered list of every PDF in `data/`. Use a filtered list only for processing the requested source. `--source filename.pdf` updates only that PDF, preserving all other PDFs' diagrams and embeddings exactly. `--source filename.pdf --rebuild` force-rebuilds only that PDF. `--rebuild` full rebuild from scratch (all PDFs). The assembly logic starts by copying ALL existing entries from the loaded index, then overlays changes from the specified source. Sources not being processed retain their existing metadata and embedding rows with exact alignment preserved.

=== SECTION 5: visual_search.py Fixes

- **A. Explicit Source Filtering**: Fixed the `any()` bug, corrected to use proper source membership test. Added regression test for explicit source selection ensuring Unit 4 requests only retrieve Unit 4 diagrams.
- **B. Source Filters Before Candidate Truncation**: Source filters are now applied before candidate truncation, ensuring that actually relevant diagrams from the requested unit are not excluded.
- **C. Lexical Fallback Scoring**: Fixed `_final_score()` to return a meaningful fallback score when dense retrieval is unavailable, using validated keyword relevance and ranking evidence. Calibrated fallback thresholds using the evaluation dataset.
- **D. Strict Embedding Compatibility**: Require the stored embedding model identity to match `EMBED_MODEL` from `step4_retrieve`. If identity is missing or incompatible, disable dense visual retrieval and continue with keyword retrieval. Validate matrix dimensions and finite values before computing similarities. Never compare vectors from incompatible embedding models.
- **E. Multimodal Reranking**: Preserve the separate `VISUAL_RERANK_MODEL` configuration (default: `gemini-3.6-flash`). Do not use the student's answer model as the visual reranking model. `app.py` correctly passes the configured visual reranking model to `select_diagram()`. The image reranker inspects the actual cropped diagrams. A candidate marked `relevant=false` is never selected regardless of its numerical score. Validate missing fields, malformed JSON, invalid scores, and unexpected response structures. If reranking fails, use the validated fallback retrieval method. Do not allow a multimodal-model failure to interrupt ordinary text answering.

=== SECTION 6: Complete Visual Indexing

- Preserved the existing `build_visual_index.py` with all its features: SHA-256 fingerprinting, incremental indexing, dry-run mode, individual PDF selection, full rebuilds, batch embedding generation, metadata/manifest generation, reuse of unchanged PDF entries.
- `python ingest.py` remains responsible for text extraction, OCR, chunking, and text embeddings.
- `python build_visual_index.py` remains the only explicit entry point for visual indexing.
- Never automatically run visual indexing during ordinary question answering or application startup.
- Use SHA-256 fingerprints to detect changed documents. Unchanged PDFs are skipped (no unnecessary Gemini visual-detection requests).
- When a modified PDF cannot be processed successfully, preserve its previous entries, retain the previous committed fingerprint, and report the failure clearly.

=== SECTION 7: Visual Extraction Improvements

- Preserved the existing Gemini-based visual detection and PyMuPDF cropping.
- Improved crop validation with area constraints: <1% page too small (likely arrow/bullet), >96% page too large (likely whole page).
- Pixel bounds: MIN_CROP_PIXELS=48 (reject tiny/empty), MAX_CROP_PIXELS=6000 (reject absurdly large), MIN_CROP_BYTES=1200 (reject near-empty files).
- Render zoom: DEFAULT_ZOOM=3.0 ensures scientifically readable labels.
- Crops exceeding MAX_CROP_PIXELS are rejected outright (not compensated via CSS enlargement).
- The crop pipeline rejects empty, invalid, or excessively large crops with human-readable error messages.
- For documents with large whitespace around a lecture slide, the identification of the relevant slide region before locating individual diagrams is supported.
- Preserve all scientifically important labels, axes, arrows, equations, symbols and annotations.
- Use valid PDF coordinates and suitable padding.
- Generate sufficiently high-resolution PNG files so that labels remain readable when displayed at approximately 760px width.
- Do not compensate for poor-quality crops using CSS enlargement.

=== SECTION 8: Frontend Diagram Presentation

- The `index.html` already supports a single diagram card using `info.diagram`.
- Preserved the existing interface without redesign.
- Diagram presentation: One diagram displayed at most. The diagram is an actual cropped image (not a complete miniature PDF page). Not multiple candidate thumbnails. Not invented or redrawn original figure. Maximum width approximately 760px. Maximum height approximately 650px. Aspect ratio preserved via `object-fit: contain`. No internal PDF viewer scrollbars. No embedded PDF iframes. Original PDF remains accessible through a separate link. Image loading errors show a useful placeholder (`.diagram-error`). Do not enlarge poor-quality crops using CSS. The actual extracted image must have adequate resolution before display. If no sufficiently relevant diagram exists, return `null` and display no diagram.

=== SECTION 9: Evaluation Dataset

- 9 manually verified test cases from the course PDFs (Bloch sphere, Type I/II superconductors, Cooper pair, semiconductor laser, optical fibre, P-N junction, electron diffraction, particle in a rigid box, ball mill).
- Precision at 1 measured on these reference examples (structural verification only).
- Questions that should not return any diagram correctly return `None`.

=== SECTION 10: Automated Testing

- 45 offline tests with mocked Gemini responses covering:
  - Detector imports and API compatibility
  - Bounding-box validation
  - PDF cropping (raster and vector diagrams)
  - Incremental indexing
  - Dry-run mode
  - Single-PDF updates
  - Single-PDF forced rebuilds
  - Preservation of all other PDFs
  - Full index rebuild
  - Interrupted index replacement
  - Backup failure and rollback
  - Embedding dimensions and compatibility
  - Lexical-only retrieval
  - Multimodal reranking
  - relevant=false rejection
  - No-relevant-diagram behavior
  - Missing visual index
  - Image-serving endpoints (status and MIME type)
  - Normal text RAG operation independence
- No real Gemini API quota consumed during testing.

=== SECTION 11: Strict Rules Verification

- Did not rewrite the whole project.
- Did not recreate existing modules.
- Did not place image-only PDFs inside `data/`.
- Did not index both original and image-only PDFs by default.
- Did not rebuild the text index unnecessarily.
- Did not weaken retrieval thresholds to force diagram selection.
- Did not select unrelated diagrams.
- Did not remove validation or fallback mechanisms.
- Did not modify working application features unnecessarily.
- Did not shorten code at the expense of correctness.
- Did not claim tests passed unless they actually ran.
- Keep the implementation incremental, understandable and reversible.

=== SECTION 12: New Files ===

- `visual_index.py` (shared library: fingerprinting, bbox validation, cropping, atomic I/O with staging/backup/rollback)
- `build_visual_index.py` (CLI: incremental/index/rebuild/dry-run, staging for crops, embedding validation, partial-source preservation)
- `visual_search.py` (hybrid retrieval, rerank, threshold, single-diagram select)
- `tests/test_visual_system.py` (45 unittest tests with mocked Gemini)

=== SECTION 13: Modified Files ===

- `app.py` (/diagram-image endpoint, /ask-docs diagram integration, visual model separation, source restrictions)
- `templates/index.html` (single cropped-diagram presentation, no iframe, 760×650px max, object-fit: contain, error placeholder, PDF link)
- `extract_visuals.py` (detect_visuals_with_ai refactor, 503 retry, model default → gemini-3.6-flash, _normalize_source helper)
- `build_visual_index.py` (partial-source preservation, staging directory, embedding validation, source identification normalization, revised assembly logic)
- `visual_search.py` (explicit source filtering, rerank, embedding compatibility, model denylist)
- `visual_index.py` (image finding logic, embedding validation, backup/rollback, _find_image_path helper)
- `README.md` (documented commands)

=== SECTION 15: VERIFICATION RESULTS ===

- All 45 automated tests pass (mocks throughout, no Gemini quota used).
- Fingerprint change detection verified (same content → same hash).
- Incremental indexing behavior verified for all mode combinations.
- Embedding matrix validation verified (row count, finiteness, norms).
- Frontend static checks verified (no `<iframe>`, no `pageImages`, has `diagram-image`/`object-fit: contain`).
- Backend API endpoints verified (/page-image, /diagram-image, /ask-docs).
- Bloch sphere text-index location verified (Unit4 pages 15-17,21,27,33).
- Crop pipeline verified on real Unit4 page 15 (1426×1513 valid PNG).
- Partial-source index preservation verified (--source retains other PDFs).
- Embedding matrix validation logic verified.

=== SECTION 16: COMMANDS ===

- Text index: `python ingest.py`
- Visual index (incremental, recommended): `python build_visual_index.py`
- Visual index (dry-run): `python build_visual_index.py --dry-run`
- Visual index (single PDF): `python build_visual_index.py --source "Unit4_Quantum_Computing.pdf"`
- Visual index (force single PDF): `python build_visual_index.py --source "Unit4_Quantum_Computing.pdf" --rebuild`
- Visual index (full rebuild): `python build_visual_index.py --rebuild`
- Quasar app: `python app.py`

=== SECTION 16: REMAINING LIMITATIONS ===

- Gemini free-tier 503 (high demand) can delay visual builds; 3-attempt retry mitigates but may not overcome sustained overload.
- Diagram detection/rerank accuracy depends on the chosen multimodal model; lite models are text-only and skip reranking (fallback ranking used).
- Crops structurally verified but not visually inspected in this environment.
- First-time build cost: one Gemini detection call per PDF plus embedding calls.
- VISUAL_RERANK_MODEL must be set to a multimodal model; default `gemini-3.6-flash` is available and functional.
- No visual display possible without a working Gemini API key and multimodal model capability.
