"""Automated tests for Quasar's visual-diagram system.

Run with::

    python tests/test_visual_system.py
    # or
    python -m unittest tests.test_visual_system -v

External Gemini calls are always mocked; no real API quota is consumed.
"""

import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import visual_index
import visual_search
import build_visual_index
import app as appmod


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
class TempIndexMixin:
    """Redirect the visual-index module paths into a temp directory."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.images = os.path.join(self.root, "images")
        os.makedirs(self.images, exist_ok=True)

        self._saved = {
            name: getattr(visual_index, name)
            for name in (
                "VISUAL_INDEX_DIR",
                "IMAGES_DIR",
                "META_PATH",
                "EMBEDDINGS_PATH",
                "MANIFEST_PATH",
                "STAGING_DIR",
            )
        }
        visual_index.VISUAL_INDEX_DIR = self.root
        visual_index.IMAGES_DIR = self.images
        visual_index.META_PATH = os.path.join(self.root, "visual_meta.json")
        visual_index.EMBEDDINGS_PATH = os.path.join(self.root, "embeddings.npy")
        visual_index.MANIFEST_PATH = os.path.join(self.root, "manifest.json")
        visual_index.STAGING_DIR = os.path.join(self.root, ".staging")

    def tearDown(self):
        for name, value in self._saved.items():
            setattr(visual_index, name, value)
        self._tmp.cleanup()

    def write_image(self, name, size=2000):
        path = os.path.join(self.images, name)
        with open(path, "wb") as handle:
            handle.write(b"\x89PNG\r\n\x1a\n" + b"0" * size)
        return path

    def make_pdf(self, name="Doc.pdf", pages=2):
        import pymupdf

        path = os.path.join(self.root, name)
        doc = pymupdf.open()
        for i in range(pages):
            page = doc.new_page(width=595, height=842)
            page.insert_text((72, 72), f"Page {i + 1} content", fontsize=12)
        doc.save(path)
        doc.close()
        return path


def make_diagram(diagram_id, source="Unit4_Quantum_Computing.pdf", page=3,
                 description="bloch sphere diagram", image="d.png",
                 fingerprint="deadbeef", embed_model="gemini-embedding-2"):
    return {
        "id": diagram_id,
        "source": source,
        "page": page,
        "description": description,
        "keywords": ["bloch", "sphere", "qubit"],
        "topics": ["quantum computing"],
        "box_2d": [100, 100, 800, 800],
        "image": image,
        "width": 800,
        "height": 600,
        "bytes": 2000,
        "pdf_fingerprint": fingerprint,
        "embed_model": embed_model,
    }


# ---------------------------------------------------------------------------
# Bounding-box validation
# ---------------------------------------------------------------------------
class TestBoxValidation(TempIndexMixin, unittest.TestCase):
    def test_valid_box(self):
        import pymupdf

        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        ok, reason, clean = visual_index.validate_box([100, 100, 800, 800], page)
        self.assertTrue(ok, reason)
        self.assertEqual(clean, [100, 100, 800, 800])
        doc.close()

    def test_rejects_malformed(self):
        ok, reason, clean = visual_index.validate_box([1, 2, 3], None)
        self.assertFalse(ok)
        self.assertIsNone(clean)

    def test_rejects_unordered(self):
        ok, reason, _ = visual_index.validate_box([800, 100, 100, 800], "page")
        self.assertFalse(ok)

    def test_rejects_tiny(self):
        import pymupdf

        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        ok, reason, _ = visual_index.validate_box([100, 100, 110, 110], page)
        self.assertFalse(ok)
        self.assertIn("too little", reason)
        doc.close()

    def test_rejects_whole_page(self):
        import pymupdf

        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        ok, reason, _ = visual_index.validate_box([0, 0, 1000, 1000], page)
        self.assertFalse(ok)
        self.assertIn("too much", reason)
        doc.close()


# ---------------------------------------------------------------------------
# Cropping
# ---------------------------------------------------------------------------
class TestCropping(TempIndexMixin, unittest.TestCase):
    def test_crop_success(self):
        import pymupdf

        pdf = self.make_pdf()
        doc = pymupdf.open(pdf)
        out = os.path.join(self.images, "crop.png")
        result = visual_index.crop_and_validate(doc, 1, [100, 100, 700, 700], out)
        doc.close()
        self.assertTrue(os.path.exists(out))
        self.assertGreater(result["width"], 0)
        self.assertGreater(result["height"], 0)
        self.assertEqual(result["image"], "crop.png")

    def test_crop_rejects_out_of_range_page(self):
        import pymupdf

        pdf = self.make_pdf(pages=1)
        doc = pymupdf.open(pdf)
        with self.assertRaises(ValueError):
            visual_index.crop_and_validate(doc, 5, [100, 100, 700, 700],
                                           os.path.join(self.images, "x.png"))
        doc.close()

    def test_crop_rejects_invalid_box(self):
        import pymupdf

        pdf = self.make_pdf()
        doc = pymupdf.open(pdf)
        with self.assertRaises(ValueError):
            visual_index.crop_and_validate(doc, 1, [10, 10, 20, 20],
                                           os.path.join(self.images, "y.png"))
        doc.close()


# ---------------------------------------------------------------------------
# Metadata consistency + commit/load
# ---------------------------------------------------------------------------
class TestIndexCommit(TempIndexMixin, unittest.TestCase):
    def test_commit_and_reload(self):
        import numpy as np

        self.write_image("a.png")
        diagram = make_diagram("a", image="a.png")
        manifest = {
            "embed_model": "gemini-embedding-2",
            "diagrams": 1,
            "sources": ["Unit4_Quantum_Computing.pdf"],
            "fingerprints": {"Unit4_Quantum_Computing.pdf": "deadbeef"},
            "built_at": "now",
        }
        ok, message = visual_index.commit_visual_index(
            [diagram], np.asarray([[0.1, 0.2, 0.3]], dtype=np.float32), manifest
        )
        self.assertTrue(ok, message)
        index = visual_index.load_visual_index()
        self.assertEqual(len(index["diagrams"]), 1)
        self.assertIsNotNone(index["embeddings"])
        self.assertEqual(index["diagrams"][0]["id"], "a")

    def test_commit_refuses_empty(self):
        ok, message = visual_index.commit_visual_index([], None, {})
        self.assertFalse(ok)

    def test_commit_refuses_missing_image(self):
        diagram = make_diagram("a", image="missing.png")
        ok, message = visual_index.commit_visual_index([diagram], None, {})
        self.assertFalse(ok)
        self.assertIn("not found", message)

    def test_validate_index_structure_reports_missing_image(self):
        diagram = make_diagram("a", image="nope.png")
        problems = visual_index.validate_index_structure([diagram], None)
        self.assertTrue(any("missing" in p for p in problems))

    def test_backup_created_on_replace(self):
        import numpy as np

        self.write_image("a.png")
        diagram = make_diagram("a", image="a.png")
        manifest = {"embed_model": "gemini-embedding-2", "diagrams": 1,
                    "sources": ["s"], "fingerprints": {}, "built_at": "t"}
        visual_index.commit_visual_index([diagram], np.asarray([[0.1]], dtype=np.float32), manifest)
        # second commit should create a backup
        visual_index.commit_visual_index([diagram], np.asarray([[0.1]], dtype=np.float32), manifest)
        backups = [d for d in os.listdir(self.root) if d.startswith(".backup_")]
        self.assertTrue(backups)


# ---------------------------------------------------------------------------
# Fingerprint
# ---------------------------------------------------------------------------
class TestFingerprint(TempIndexMixin, unittest.TestCase):
    def test_fingerprint_changes(self):
        path = os.path.join(self.root, "f.bin")
        with open(path, "wb") as handle:
            handle.write(b"hello")
        first = visual_index.compute_fingerprint(path)
        with open(path, "wb") as handle:
            handle.write(b"hello world")
        second = visual_index.compute_fingerprint(path)
        self.assertNotEqual(first, second)
        self.assertEqual(len(first), 64)


# ---------------------------------------------------------------------------
# Diagram lookup / secure path resolution
# ---------------------------------------------------------------------------
class TestDiagramLookup(TempIndexMixin, unittest.TestCase):
    def test_get_diagram(self):
        self.write_image("a.png")
        diagram = make_diagram("a", image="a.png")
        visual_index.commit_visual_index([diagram], None,
            {"embed_model": "gemini-embedding-2", "diagrams": 1,
             "sources": ["s"], "fingerprints": {}, "built_at": "t"})
        found = visual_index.get_diagram("a")
        self.assertIsNotNone(found)
        self.assertEqual(found["id"], "a")
        self.assertIsNone(visual_index.get_diagram("unknown"))

    def test_resolve_rejects_traversal(self):
        bad = make_diagram("a", image="../../etc/passwd")
        self.assertIsNone(visual_index.resolve_diagram_image_path(bad))

    def test_resolve_rejects_absolute(self):
        bad = make_diagram("a", image="C:\\Windows\\win.ini")
        self.assertIsNone(visual_index.resolve_diagram_image_path(bad))

    def test_resolve_valid(self):
        self.write_image("a.png")
        good = make_diagram("a", image="a.png")
        self.assertIsNotNone(visual_index.resolve_diagram_image_path(good))


# ---------------------------------------------------------------------------
# Visual search: keyword + semantic + source restriction + compatibility
# ---------------------------------------------------------------------------
class TestVisualSearch(TempIndexMixin, unittest.TestCase):
    def _seed(self, embeddings=None, embed_model="gemini-embedding-2"):
        import numpy as np

        diagrams = [
            make_diagram("bloch", description="bloch sphere diagram of a qubit",
                         image="bloch.png", page=3),
            make_diagram("laser", description="semiconductor laser energy band diagram",
                         image="laser.png", page=5),
        ]
        for d in diagrams:
            self.write_image(d["image"])
        manifest = {"embed_model": embed_model, "diagrams": len(diagrams),
                    "sources": ["Unit4_Quantum_Computing.pdf"],
                    "fingerprints": {}, "built_at": "t"}
        matrix = None
        if embeddings is not None:
            matrix = np.asarray(embeddings, dtype=np.float32)
        visual_index.commit_visual_index(diagrams, matrix, manifest)
        return diagrams

    def test_keyword_search(self):
        self._seed(embeddings=None)
        results = visual_search.search_diagrams("bloch sphere")
        self.assertTrue(results)
        self.assertEqual(results[0]["id"], "bloch")

    def test_semantic_search(self):
        # bloch vector close to [1,0], laser close to [0,1]
        self._seed(embeddings=[[1.0, 0.0], [0.0, 1.0]])
        with mock.patch.object(visual_search, "_embed_query", return_value=[1.0, 0.0]):
            results = visual_search.search_diagrams("bloch sphere qubit")
        self.assertTrue(results)
        self.assertEqual(results[0]["id"], "bloch")
        self.assertGreater(results[0]["dense"], 0.9)

    def test_embedding_incompatible_disables_dense(self):
        self._seed(embeddings=[[1.0, 0.0], [0.0, 1.0]], embed_model="some-other-model")
        with mock.patch.object(visual_search, "_embed_query", return_value=[1.0, 0.0]) as m:
            results = visual_search.search_diagrams("bloch sphere")
        m.assert_not_called()
        self.assertTrue(results)
        self.assertEqual(results[0]["dense"], 0.0)

    def test_source_restriction(self):
        self._seed(embeddings=None)
        # add a laser diagram from a different source
        results = visual_search.search_diagrams("laser", source="Unit1_Semiconductor.pdf")
        self.assertEqual(results, [])

    def test_unavailable_index(self):
        results = visual_search.search_diagrams("anything")
        self.assertEqual(results, [])


# ---------------------------------------------------------------------------
# Reranking
# ---------------------------------------------------------------------------
class TestRerank(TempIndexMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.write_image("a.png")
        self.candidate = make_diagram("a", image="a.png")

    def test_text_only_model_skips(self):
        candidates, available = visual_search.rerank_candidates(
            "q", [self.candidate], model="gemini-3.5-flash-lite"
        )
        self.assertFalse(available)
        self.assertIsNone(candidates[0].get("rerank"))

    def test_multimodal_rerank_scores(self):
        fake_response = mock.Mock()
        fake_response.text = json.dumps({"relevant": True, "score": 0.9, "reason": "match"})
        fake_client = mock.Mock()
        fake_client.models.generate_content.return_value = fake_response
        with mock.patch("google.genai.Client", return_value=fake_client):
            candidates, available = visual_search.rerank_candidates(
                "bloch sphere", [self.candidate], model="gemini-3.6-flash"
            )
        self.assertTrue(available)
        self.assertEqual(candidates[0]["rerank"], 0.9)

    def test_multimodal_failure_falls_back(self):
        fake_client = mock.Mock()
        fake_client.models.generate_content.side_effect = RuntimeError("boom")
        with mock.patch("google.genai.Client", return_value=fake_client):
            candidates, available = visual_search.rerank_candidates(
                "q", [self.candidate], model="gemini-3.6-flash"
            )
        self.assertFalse(available)


# ---------------------------------------------------------------------------
# Selection + thresholds
# ---------------------------------------------------------------------------
class TestSelection(TempIndexMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.write_image("bloch.png")
        self.write_image("laser.png")
        diagrams = [
            make_diagram("bloch", description="bloch sphere diagram", image="bloch.png"),
            make_diagram("laser", description="semiconductor laser", image="laser.png"),
        ]
        import numpy as np

        visual_index.commit_visual_index(
            diagrams,
            np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            {"embed_model": "gemini-embedding-2", "diagrams": 2,
             "sources": ["Unit4_Quantum_Computing.pdf"], "fingerprints": {}, "built_at": "t"},
        )

    def test_selects_best_with_rerank(self):
        with mock.patch.object(visual_search, "search_diagrams") as search, \
             mock.patch.object(visual_search, "rerank_candidates") as rerank:
            search.return_value = [dict(make_diagram("bloch"), score=0.5, dense=0.9)]
            rerank.return_value = (
                [dict(make_diagram("bloch"), score=0.5, dense=0.9, rerank=0.95)],
                True,
            )
            result = visual_search.select_diagram("bloch sphere", model="gemini-3.6-flash")
        self.assertIsNotNone(result)
        self.assertEqual(result["id"], "bloch")
        self.assertTrue(result["url"].startswith("/diagram-image?id="))

    def test_no_selection_below_threshold(self):
        with mock.patch.object(visual_search, "search_diagrams") as search, \
             mock.patch.object(visual_search, "rerank_candidates") as rerank:
            search.return_value = [dict(make_diagram("bloch"), score=0.5, dense=0.9)]
            rerank.return_value = (
                [dict(make_diagram("bloch"), score=0.5, dense=0.9, rerank=0.1)],
                True,
            )
            result = visual_search.select_diagram("unrelated", model="gemini-3.6-flash")
        self.assertIsNone(result)

    def test_no_candidates_returns_none(self):
        with mock.patch.object(visual_search, "search_diagrams", return_value=[]):
            self.assertIsNone(visual_search.select_diagram("anything"))

    def test_fallback_uses_dense_threshold(self):
        with mock.patch.object(visual_search, "search_diagrams") as search, \
             mock.patch.object(visual_search, "rerank_candidates") as rerank:
            search.return_value = [dict(make_diagram("bloch"), score=0.5, dense=0.8)]
            rerank.return_value = (
                [dict(make_diagram("bloch"), score=0.5, dense=0.8, rerank=None)],
                False,
            )
            result = visual_search.select_diagram("bloch", model="gemini-3.6-flash")
        self.assertIsNotNone(result)
        self.assertEqual(result["id"], "bloch")


# ---------------------------------------------------------------------------
# Incremental build planning (dry-run, no API calls)
# ---------------------------------------------------------------------------
class TestIncrementalBuild(TempIndexMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.data_dir = os.path.join(self.root, "data")
        os.makedirs(self.data_dir, exist_ok=True)
        self._saved_data = build_visual_index.DATA_DIR
        build_visual_index.DATA_DIR = self.data_dir

    def tearDown(self):
        build_visual_index.DATA_DIR = self._saved_data
        super().tearDown()

    def _run(self, argv):
        from io import StringIO

        buffer = StringIO()
        with mock.patch("sys.stdout", buffer):
            code = build_visual_index.main(argv)
        return code, buffer.getvalue()

    def test_dry_run_new(self):
        pdf = self.make_pdf("Unit4_Quantum_Computing.pdf")
        # move pdf into data dir
        os.replace(pdf, os.path.join(self.data_dir, "Unit4_Quantum_Computing.pdf"))
        code, out = self._run(["--dry-run"])
        self.assertEqual(code, 0)
        self.assertIn("new", out)
        self.assertIn("Dry run", out)

    def test_dry_run_unchanged(self):
        import numpy as np

        source = "Unit4_Quantum_Computing.pdf"
        self.make_pdf(source)
        os.replace(os.path.join(self.root, source), os.path.join(self.data_dir, source))
        # seed an index with matching fingerprint
        fingerprint = visual_index.compute_fingerprint(os.path.join(self.data_dir, source))
        self.write_image("a.png")
        diagram = make_diagram("a", image="a.png")
        visual_index.commit_visual_index(
            [diagram], np.asarray([[0.1, 0.2]], dtype=np.float32),
            {"embed_model": "gemini-embedding-2", "diagrams": 1, "sources": [source],
             "fingerprints": {source: fingerprint}, "built_at": "t"},
        )
        code, out = self._run(["--dry-run"])
        self.assertEqual(code, 0)
        self.assertIn("unchanged", out)

    def test_dry_run_modified(self):
        import numpy as np

        source = "Unit4_Quantum_Computing.pdf"
        self.make_pdf(source)
        os.replace(os.path.join(self.root, source), os.path.join(self.data_dir, source))
        self.write_image("a.png")
        diagram = make_diagram("a", image="a.png")
        visual_index.commit_visual_index(
            [diagram], np.asarray([[0.1, 0.2]], dtype=np.float32),
            {"embed_model": "gemini-embedding-2", "diagrams": 1, "sources": [source],
             "fingerprints": {source: "stale-fingerprint"}, "built_at": "t"},
        )
        code, out = self._run(["--dry-run"])
        self.assertEqual(code, 0)
        self.assertIn("modified", out)

    def test_dry_run_deleted(self):
        # one real PDF is present; the index also references a source that no
        # longer exists in data/, which must be reported for deletion
        present = "Unit4_Quantum_Computing.pdf"
        self.make_pdf(present)
        os.replace(os.path.join(self.root, present), os.path.join(self.data_dir, present))
        self.write_image("a.png")
        diagram = make_diagram("a", image="a.png", source="Gone.pdf")
        visual_index.commit_visual_index(
            [diagram], None,
            {"embed_model": "gemini-embedding-2", "diagrams": 1, "sources": ["Gone.pdf"],
             "fingerprints": {"Gone.pdf": "x"}, "built_at": "t"},
        )
        code, out = self._run(["--dry-run"])
        self.assertEqual(code, 0)
        self.assertIn("delete", out)


# ---------------------------------------------------------------------------
# App: /page-image and /diagram-image endpoints
# ---------------------------------------------------------------------------
class TestPageImageEndpoint(unittest.TestCase):
    def setUp(self):
        self.client = appmod.app.test_client()
        self._saved_pymupdf = appmod.pymupdf

    def tearDown(self):
        appmod.pymupdf = self._saved_pymupdf

    def test_valid_png(self):
        r = self.client.get("/page-image", query_string={
            "source": "Unit4_Quantum_Computing.pdf", "page": 1})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers.get("Content-Type"), "image/png")
        self.assertTrue(r.data.startswith(b"\x89PNG"))

    def test_invalid_source(self):
        r = self.client.get("/page-image", query_string={"source": "nope.pdf", "page": 1})
        self.assertEqual(r.status_code, 404)

    def test_invalid_page(self):
        r = self.client.get("/page-image", query_string={
            "source": "Unit4_Quantum_Computing.pdf", "page": 99999})
        self.assertEqual(r.status_code, 404)

    def test_missing_pymupdf(self):
        appmod.pymupdf = None
        r = self.client.get("/page-image", query_string={
            "source": "Unit4_Quantum_Computing.pdf", "page": 1})
        self.assertEqual(r.status_code, 503)

    def test_render_failure(self):
        class FakePage:
            def get_pixmap(self, *a, **k):
                raise RuntimeError("render boom")

        class FakeDoc:
            def __len__(self):
                return 10

            def __getitem__(self, i):
                return FakePage()

            def close(self):
                pass

        class FakePymupdf:
            def open(self, path):
                return FakeDoc()

        appmod.pymupdf = FakePymupdf()
        r = self.client.get("/page-image", query_string={
            "source": "Unit4_Quantum_Computing.pdf", "page": 1})
        self.assertEqual(r.status_code, 500)


class TestDiagramImageEndpoint(TempIndexMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.client = appmod.app.test_client()

    def test_invalid_id(self):
        r = self.client.get("/diagram-image", query_string={"id": "nope"})
        self.assertEqual(r.status_code, 404)

    def test_traversal_id(self):
        r = self.client.get("/diagram-image", query_string={"id": "../../etc/passwd"})
        self.assertEqual(r.status_code, 404)

    def test_valid_diagram(self):
        import numpy as np

        self.write_image("a.png")
        diagram = make_diagram("a", image="a.png")
        visual_index.commit_visual_index(
            [diagram], np.asarray([[0.1, 0.2]], dtype=np.float32),
            {"embed_model": "gemini-embedding-2", "diagrams": 1,
             "sources": ["s"], "fingerprints": {}, "built_at": "t"},
        )
        r = self.client.get("/diagram-image", query_string={"id": "a"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers.get("Content-Type"), "image/png")


# ---------------------------------------------------------------------------
# Frontend static checks
# ---------------------------------------------------------------------------
class TestFrontend(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(BASE_DIR, "templates", "index.html"), encoding="utf-8") as handle:
            self.html = handle.read()

    def test_no_iframe_in_frontend(self):
        self.assertNotIn("<iframe", self.html.lower())
        self.assertNotIn('createElement("iframe")', self.html)
        self.assertNotIn("createElement('iframe')", self.html)

    def test_no_old_page_image_class(self):
        self.assertNotIn("page-image-row", self.html)
        self.assertNotIn("pageImages", self.html)

    def test_has_diagram_image_element(self):
        self.assertIn("diagram-image", self.html)
        self.assertIn("diagram-error", self.html)
        self.assertIn("object-fit: contain", self.html)


if __name__ == "__main__":
    unittest.main(verbosity=2)