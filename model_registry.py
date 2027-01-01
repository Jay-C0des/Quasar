"""Centralized Gemini model registry for Quasar.

This module is the single source of truth for every Gemini model the
application can offer.  Both the Flask backend (validation, defaults, request
building) and the rendered frontend (the model selector and the thinking-level
selector) derive their data from here, so a model is never "cosmetically"
added: if it appears in the UI it is a real, validated, request-capable model.

Design notes
------------
* Model metadata is defined once in :data:`MODELS`.
* ``ALLOWED_MODELS`` / ``DEFAULT_MODEL`` in ``app.py`` are derived from this
  registry, not duplicated.
* ``visual_index.TEXT_ONLY_MODELS`` is derived from ``image_input`` so the
  visual reranker never sends an image to a text-only model.
* Gemini 4 uses the unified ``thinking_level`` configuration and rejects the
  legacy ``thinking_budget`` / ``MINIMAL`` settings; Gemini 3 keeps its
  existing behaviour.  ``supports_sampling_params`` records whether the legacy
  ``temperature`` / ``top_p`` / ``top_k`` parameters have any effect.

The registry is import-safe: importing it never performs network or filesystem
work.
"""

from __future__ import annotations

from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Thinking-level constants (exact API values; Gemini 3 and 4 share the names)
# ---------------------------------------------------------------------------
THINKING_MINIMAL = "MINIMAL"
THINKING_LOW = "LOW"
THINKING_MEDIUM = "MEDIUM"
THINKING_HIGH = "HIGH"
THINKING_XHIGH = "XHIGH"

# Human-friendly labels for the settings dropdown.
THINKING_LABELS = {
    THINKING_MINIMAL: "Minimal (fastest)",
    THINKING_LOW: "Low",
    THINKING_MEDIUM: "Medium (balanced)",
    THINKING_HIGH: "High (deep)",
    THINKING_XHIGH: "Extra high (maximum)",
}


class ModelSpec:
    """Immutable-ish description of one selectable Gemini model."""

    __slots__ = (
        "api_id",
        "display_name",
        "description",
        "family",
        "access_notes",
        "multimodal",
        "image_input",
        "thinking_levels",
        "default_thinking_level",
        "supports_generate_content",
        "enabled_ui",
        "capability_tier",
        "fallback_eligible",
    )

    def __init__(
        self,
        api_id: str,
        display_name: str,
        description: str,
        family: str,
        access_notes: str,
        multimodal: bool,
        image_input: bool,
        thinking_levels: List[str],
        default_thinking_level: str,
        supports_generate_content: bool = True,
        enabled_ui: bool = True,
        capability_tier: int = 2,
        fallback_eligible: bool = True,
    ) -> None:
        self.api_id = api_id
        self.display_name = display_name
        self.description = description
        self.family = family
        self.access_notes = access_notes
        self.multimodal = multimodal
        self.image_input = image_input
        self.thinking_levels = list(thinking_levels)
        self.default_thinking_level = default_thinking_level
        self.supports_generate_content = supports_generate_content
        self.enabled_ui = enabled_ui
        self.capability_tier = capability_tier
        self.fallback_eligible = fallback_eligible

    def as_dict(self) -> Dict[str, object]:
        return {
            "api_id": self.api_id,
            "display_name": self.display_name,
            "description": self.description,
            "family": self.family,
            "access_notes": self.access_notes,
            "multimodal": self.multimodal,
            "image_input": self.image_input,
            "thinking_levels": list(self.thinking_levels),
            "default_thinking_level": self.default_thinking_level,
            "supports_generate_content": self.supports_generate_content,
            "enabled_ui": self.enabled_ui,
            "capability_tier": self.capability_tier,
            "fallback_eligible": self.fallback_eligible,
        }


# ---------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------
# Gemini 4 family.  All four accept text, images, audio, video and PDFs and
# support the standard GenerateContent API.  None of them accept the legacy
# ``thinking_budget`` or ``MINIMAL`` settings, and all ignore ``temperature`` /
# ``top_p`` / ``top_k``.
_GEMINI4_ACCESS = "Requires Gemini 4 API access for this API key."

MODELS: Dict[str, ModelSpec] = {
    "gemini-4-hydrogen": ModelSpec(
        api_id="gemini-4-hydrogen",
        display_name="Gemini 4 Hydrogen",
        description="Fast everyday AI and multimodal assistance.",
        family="Gemini 4",
        access_notes=_GEMINI4_ACCESS,
        multimodal=True,
        image_input=True,
        thinking_levels=[THINKING_LOW, THINKING_MEDIUM, THINKING_HIGH, THINKING_XHIGH],
        default_thinking_level=THINKING_MEDIUM,
        capability_tier=3,
    ),
    # Gemini 3 family (preserved).  The lite models are treated as text-only by
    # the visual system; the flash models are multimodal.
    "gemini-3.8-flash": ModelSpec(
        api_id="gemini-3.8-flash",
        display_name="Gemini 3.8 Flash",
        description="Most capable free model. Best for complex reasoning, coding, long tasks.",
        family="Gemini 3",
        access_notes="Available on the free tier.",
        multimodal=True,
        image_input=True,
        thinking_levels=[THINKING_LOW, THINKING_MEDIUM, THINKING_HIGH],
        default_thinking_level=THINKING_MEDIUM,
        capability_tier=2,
    ),
    "gemini-3.6-flash": ModelSpec(
        api_id="gemini-3.6-flash",
        display_name="Gemini 3.6 Flash",
        description="Balanced speed + smarts. Good for general use, multimodal tasks.",
        family="Gemini 3",
        access_notes="Available on the free tier.",
        multimodal=True,
        image_input=True,
        thinking_levels=[THINKING_MINIMAL, THINKING_LOW, THINKING_MEDIUM, THINKING_HIGH],
        default_thinking_level=THINKING_MEDIUM,
    ),
    "gemini-3.5-flash-lite": ModelSpec(
        api_id="gemini-3.5-flash-lite",
        display_name="Gemini 3.5 Flash-Lite",
        description="Fastest, lightest. Best for simple Q&A, translations, quick tasks.",
        family="Gemini 3",
        access_notes="Available on the free tier.",
        multimodal=False,
        image_input=False,
        thinking_levels=[THINKING_MINIMAL, THINKING_LOW, THINKING_MEDIUM, THINKING_HIGH],
        default_thinking_level=THINKING_MINIMAL,
        capability_tier=1,
    ),
    "gemini-3.1-flash-lite": ModelSpec(
        api_id="gemini-3.1-flash-lite",
        display_name="Gemini 3.1 Flash-Lite",
        description="Slightly older lite. Good for basic agentic tasks and data processing.",
        family="Gemini 3",
        access_notes="Available on the free tier.",
        multimodal=False,
        image_input=False,
        thinking_levels=[THINKING_MINIMAL, THINKING_LOW, THINKING_MEDIUM, THINKING_HIGH],
        default_thinking_level=THINKING_MINIMAL,
        capability_tier=1,
    ),
}

# Order in which models appear in the UI (and therefore in ALLOWED_MODELS).
UI_ORDER: List[str] = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]

# Family order for the grouped selector.
FAMILY_ORDER: List[str] = ["Gemini 4", "Gemini 3"]

DEFAULT_MODEL_ID = "gemini-4-hydrogen"


# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------
def get_model(api_id: str) -> Optional[ModelSpec]:
    """Return the :class:`ModelSpec` for ``api_id`` or ``None``."""
    if not api_id:
        return None
    return MODELS.get(str(api_id).strip())


def is_valid_model(api_id: str) -> bool:
    """True when ``api_id`` is a known, UI-enabled, generation-capable model."""
    spec = get_model(api_id)
    return bool(spec and spec.enabled_ui and spec.supports_generate_content)


def allowed_model_ids() -> List[str]:
    """Model IDs accepted by backend validation, in UI order."""
    return [mid for mid in UI_ORDER if is_valid_model(mid)]


def default_model_id() -> str:
    """The default model ID (Gemini 4 Hydrogen)."""
    return DEFAULT_MODEL_ID if is_valid_model(DEFAULT_MODEL_ID) else allowed_model_ids()[0]


def is_gemini4(api_id: str) -> bool:
    spec = get_model(api_id)
    return bool(spec and spec.family == "Gemini 4")


def supports_sampling_params(api_id: str) -> bool:
    """Whether ``temperature`` / ``top_p`` / ``top_k`` affect this model.

    Gemini 4 (like Gemini 3) ignores custom sampling parameters, so callers must
    not send them.  Kept as a function so the rule lives in one place.
    """
    return not is_gemini4(api_id)


def supports_images(api_id: str) -> bool:
    spec = get_model(api_id)
    return bool(spec and spec.image_input)


def is_text_only(api_id: str) -> bool:
    spec = get_model(api_id)
    return bool(spec and not spec.image_input)


def text_only_model_ids() -> List[str]:
    """IDs of models that must never receive image requests."""
    return [mid for mid in UI_ORDER if is_text_only(mid)]


def supports_thinking(api_id: str) -> bool:
    spec = get_model(api_id)
    return bool(spec and spec.thinking_levels)


def thinking_levels_for(api_id: str) -> List[str]:
    spec = get_model(api_id)
    return list(spec.thinking_levels) if spec else []


def default_thinking_level(api_id: str) -> Optional[str]:
    spec = get_model(api_id)
    return spec.default_thinking_level if spec else None


def is_valid_thinking_level(api_id: str, level: Optional[str]) -> bool:
    if not level:
        return False
    return str(level).strip().upper() in thinking_levels_for(api_id)


def normalize_thinking_level(api_id: str, level: Optional[str]) -> Optional[str]:
    """Return a valid thinking level for ``api_id``.

    Falls back to the model's default when ``level`` is missing or unsupported,
    so an invalid client value can never produce a 400 from the provider.
    """
    if is_valid_thinking_level(api_id, level):
        return str(level).strip().upper()
    return default_thinking_level(api_id)


# ---------------------------------------------------------------------------
# Grouping helpers (used by the Flask template)
# ---------------------------------------------------------------------------
def ui_model_groups() -> List[Dict[str, object]]:
    """Return ``[{"family": ..., "models": [ModelSpec, ...]}, ...]`` for the UI."""
    groups: Dict[str, List[ModelSpec]] = {}
    for mid in UI_ORDER:
        spec = get_model(mid)
        if spec and spec.enabled_ui:
            groups.setdefault(spec.family, []).append(spec)
    ordered: List[Dict[str, object]] = []
    for family in FAMILY_ORDER:
        if family in groups:
            ordered.append({"family": family, "models": groups[family]})
    # Include any unexpected families defensively.
    for family, specs in groups.items():
        if family not in FAMILY_ORDER:
            ordered.append({"family": family, "models": specs})
    return ordered


def registry_for_frontend() -> List[Dict[str, object]]:
    """Serialisable registry consumed by the frontend (derived, not authored)."""
    return [get_model(mid).as_dict() for mid in UI_ORDER if get_model(mid)]