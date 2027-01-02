"""Reproducible offline benchmark for the Phase 1 latency work.

The script runs the real Flask ``/ask-docs`` pipeline with all external AI
providers mocked.  It reports actual local wall-clock timings and exact mocked
provider call counts.  The optional ``--provider-ms`` flag adds a fixed sleep to
each mocked provider call to illustrate call-count savings; it is explicitly a
simulation, not a measurement of Gemini/Groq latency.

Usage (from the repository root):
    python benchmarks/latency_phase1_benchmark.py --requests 5 --provider-ms 50
    python benchmarks/latency_phase1_benchmark.py --requests 5 --provider-ms 0 --json

The same command can be run from a baseline worktree/checkout to compare before
and after behaviour.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
from types import SimpleNamespace
from unittest import mock

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Must be set before importing app/clients; mock methods prevent real calls.
os.environ.setdefault("GEMINI_API_KEY", "benchmark-dummy-key")
os.environ.setdefault("GROQ_API_KEY", "benchmark-dummy-key")


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeEmbedResponse:
    def __init__(self, count):
        self.embeddings = [SimpleNamespace(values=[1.0, 0.0, 0.0]) for _ in range(count)]


def run_benchmark(requests_count: int, provider_ms: float, prompt: str, model: str):
    import app as appmod
    import step3_route as route
    import step4_retrieve as sr
    import step5_generate as gen

    stats = {
        "groq_clients_created": 0,
        "groq_router_calls": 0,
        "embedding_calls": 0,
        "embedding_inputs": 0,
        "generation_calls": 0,
    }
    delay = max(0.0, provider_ms) / 1000.0

    class FakeCompletions:
        @staticmethod
        def create(**kwargs):
            stats["groq_router_calls"] += 1
            if delay:
                time.sleep(delay)
            content = json.dumps({
                "intent": "answer",
                "topics": ["Zener diode"],
                "retrieval_queries": ["Zener diode"],
                "style": "standard",
            })
            message = SimpleNamespace(content=content)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    class FakeGroq:
        def __init__(self, **kwargs):
            stats["groq_clients_created"] += 1
            self.chat = SimpleNamespace(completions=FakeCompletions())

    def fake_embed(model, contents, config):
        stats["embedding_calls"] += 1
        stats["embedding_inputs"] += len(contents)
        if delay:
            time.sleep(delay)
        return FakeEmbedResponse(len(contents))

    def fake_generate(model, contents, config):
        stats["generation_calls"] += 1
        if delay:
            time.sleep(delay)
        return FakeResponse(
            "A Zener diode operates in reverse breakdown "
            "(Unit1_Semiconductor.pdf, p. 46)."
        )

    # Isolated synthetic index; no real documents or network are touched.
    meta = [{
        "text": "A Zener diode operates in reverse breakdown with a sharp Zener voltage.",
        "source": "Unit1_Semiconductor.pdf",
        "page": 46,
    }]
    vecs = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    sr._state = {
        "meta": meta,
        "vecs": vecs,
        "manifest": {"embed_model": getattr(sr, "EMBED_MODEL", "gemini-embedding-2")},
    }
    sr._lexical = {}
    if hasattr(sr, "clear_embedding_cache"):
        sr.clear_embedding_cache(reset_stats=True)
    if hasattr(route, "_reset_groq_client"):
        route._reset_groq_client()

    appmod._request_log.clear()
    appmod._operation_counters.clear()

    durations_ms = []
    statuses = []
    captured_logs = io.StringIO()
    with mock.patch.object(route, "Groq", FakeGroq), \
         mock.patch.object(sr.client.models, "embed_content", side_effect=fake_embed), \
         mock.patch.object(gen.client.models, "generate_content", side_effect=fake_generate), \
         appmod.app.test_client() as client, contextlib.redirect_stdout(captured_logs):
        for _ in range(requests_count):
            started = time.perf_counter()
            response = client.post(
                "/ask-docs",
                json={"prompt": prompt, "model": model},
            )
            durations_ms.append((time.perf_counter() - started) * 1000.0)
            statuses.append(response.status_code)

    result = {
        "requests": requests_count,
        "statuses": statuses,
        "prompt": prompt,
        "model": model,
        "simulated_provider_ms_per_call": provider_ms,
        "durations_ms": [round(value, 3) for value in durations_ms],
        "total_ms": round(sum(durations_ms), 3),
        "average_ms": round(sum(durations_ms) / len(durations_ms), 3),
        "provider_calls": stats,
    }
    if hasattr(sr, "embedding_cache_stats"):
        result["embedding_cache_stats"] = sr.embedding_cache_stats()
    if hasattr(sr, "clear_embedding_cache"):
        sr.clear_embedding_cache(reset_stats=True)
    if hasattr(route, "_reset_groq_client"):
        route._reset_groq_client()
    sr._state = {}
    sr._lexical = {}
    appmod._request_log.clear()
    appmod._operation_counters.clear()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=5)
    parser.add_argument(
        "--provider-ms",
        type=float,
        default=0.0,
        help="Simulated fixed delay per mocked provider call (not real provider latency).",
    )
    parser.add_argument("--prompt", default="What is a Zener diode?")
    parser.add_argument("--model", default="gemini-3.8-flash")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON only.")
    args = parser.parse_args()

    result = run_benchmark(
        max(1, args.requests), max(0.0, args.provider_ms), args.prompt, args.model
    )
    if args.json:
        print(json.dumps(result, sort_keys=True))
        return 0

    print("Quasar Phase 1 offline latency benchmark (all providers mocked)")
    print(f"requests={result['requests']} model={result['model']}")
    print(f"simulated_provider_ms_per_call={result['simulated_provider_ms_per_call']}")
    print(f"durations_ms={result['durations_ms']}")
    print(f"total_ms={result['total_ms']} average_ms={result['average_ms']}")
    print(f"provider_calls={result['provider_calls']}")
    if "embedding_cache_stats" in result:
        print(f"embedding_cache_stats={result['embedding_cache_stats']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
