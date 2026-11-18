"""Vision-language labeller: ask Claude to label a manoeuvre from 3-5 key frames.

The model sees the key frames in time order (crops around the surfer with wave
context) plus the wave direction and stance, and must answer with JSON constrained
by a schema: ``{"label", "confidence", "reason"}``. It never sees the rule label, so
the two labellers stay independent.

The model comes from ``SURFREAD_VLM_MODEL`` (default in ``config/vlm.yaml``).
Credentials are resolved by the Anthropic SDK (``ANTHROPIC_API_KEY`` etc.).
"""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from typing import Any, Protocol

VLM_LABELS: tuple[str, ...] = (
    "take_off", "bottom_turn", "top_turn", "snap", "cutback", "floater", "aerial", "tube",
    "other",
)  # fmt: skip

LABEL_GUIDE = """\
- take_off: start of the ride, the surfer goes from lying/paddling on the board to standing.
- bottom_turn: at the base of the wave, the surfer turns from going down the face to going \
back up it.
- top_turn: near the lip, a turn of more than 90 degrees back down the face with a wider arc.
- snap: a top turn with a very short radius, sharp and sudden, often throwing a lot of spray.
- cutback: out on the shoulder, away from the whitewater, a wide ~180 degree turn back \
towards the breaking part of the wave.
- floater: riding horizontally over the top of the breaking lip or whitewater.
- aerial: surfer and board leave the water above the lip.
- tube: the surfer is inside the curl, partly hidden by the wave.
- other: none of the above (e.g. just trimming along the face, a fall, unclear)."""

SYSTEM = (
    "You are an expert surf coach labelling manoeuvres in surf footage for a dataset. "
    "Judge only from what is visible in the frames. Be calibrated: use a low confidence "
    "when the frames are ambiguous."
)

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": list(VLM_LABELS)},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["label", "confidence", "reason"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class VlmLabel:
    """Answer of the vision-language labeller."""

    label: str
    confidence: float
    reason: str
    model: str


class VlmLabeller(Protocol):
    """Labels one manoeuvre from JPEG key frames."""

    name: str

    def label(self, images: list[bytes], context: str) -> VlmLabel | None:
        """Return a label, or None if the model could not be queried."""
        ...


def build_prompt(n_frames: int, context: str) -> str:
    """User instruction placed after the images."""
    return (
        f"The {n_frames} images above are consecutive key frames (in time order) of one "
        "segment of a surf ride, cropped around the surfer with some of the wave around them.\n"
        f"Context: {context}\n\n"
        "Which manoeuvre does the surfer perform in this segment? Choose exactly one label:\n"
        f"{LABEL_GUIDE}\n\n"
        "Answer with the label, a confidence between 0 and 1, and one short sentence "
        "explaining what in the frames supports it."
    )


def parse_answer(text: str, model: str) -> VlmLabel:
    """Parse and sanitise the JSON answer."""
    data = json.loads(text)
    label = str(data.get("label", "other"))
    if label not in VLM_LABELS:
        label = "other"
    conf = float(data.get("confidence", 0.0))
    return VlmLabel(label, min(max(conf, 0.0), 1.0), str(data.get("reason", "")), model)


class AnthropicVlm:
    """Claude via the Anthropic SDK, with JSON-schema structured output."""

    name = "anthropic"

    def __init__(self, cfg: dict[str, Any]) -> None:
        import anthropic

        self.cfg = cfg
        self.model = os.environ.get("SURFREAD_VLM_MODEL") or str(cfg["default_model"])
        # Typed as Any: request fields such as fallbacks differ across SDK versions.
        self.client: Any = anthropic.Anthropic()
        self.usage: dict[str, int] = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    def _request(
        self,
        system: str,
        content: list[dict[str, Any]],
        schema: dict[str, Any],
        effort: str,
        max_tokens: int,
    ) -> tuple[str | None, str, bool]:
        """One structured-output request: ``(json text or None, model, refused)``."""
        import anthropic

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": content}],
            "output_config": {
                "effort": effort,
                "format": {"type": "json_schema", "schema": schema},
            },
        }
        try:
            if str(self.cfg.get("refusal_fallbacks", "off")) == "default":
                resp = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
                )
            else:
                resp = self.client.messages.create(**kwargs)
        except anthropic.APIConnectionError as exc:
            print(f"warning: VLM unreachable ({exc})", file=sys.stderr)
            return None, self.model, False
        except anthropic.RateLimitError as exc:
            print(f"warning: VLM rate limited ({exc.message})", file=sys.stderr)
            return None, self.model, False
        except anthropic.APIStatusError as exc:
            print(
                f"warning: VLM request failed ({exc.status_code}: {exc.message})", file=sys.stderr
            )
            return None, self.model, False
        usage = getattr(resp, "usage", None)
        self.usage["calls"] += 1
        for k in ("input_tokens", "output_tokens"):
            self.usage[k] += int(getattr(usage, k, 0) or 0)
        if resp.stop_reason == "refusal":
            return None, str(resp.model), True
        text = next((b.text for b in resp.content if b.type == "text"), None)
        return text, str(resp.model), False

    def request_json(
        self,
        system: str,
        content: list[dict[str, Any]],
        schema: dict[str, Any],
        effort: str,
        max_tokens: int,
    ) -> tuple[str | None, str, bool]:
        """Public structured-output request (used by the coach analyst)."""
        return self._request(system, content, schema, effort, max_tokens)

    def label(self, images: list[bytes], context: str) -> VlmLabel | None:
        """Send the key frames and return the parsed label (None on API errors)."""
        content: list[dict[str, Any]] = []
        for i, img in enumerate(images):
            content.append({"type": "text", "text": f"Frame {i + 1} of {len(images)}:"})
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64.standard_b64encode(img).decode("ascii"),
                    },
                }
            )
        content.append({"type": "text", "text": build_prompt(len(images), context)})
        text, model, refused = self._request(
            SYSTEM, content, SCHEMA, str(self.cfg["effort"]), int(self.cfg["max_tokens"])
        )
        if refused:
            return VlmLabel("other", 0.0, "the model declined to label these frames", model)
        if text is None:
            return None
        try:
            return parse_answer(text, model)
        except (ValueError, TypeError) as exc:
            print(f"warning: VLM answer not valid JSON ({exc})", file=sys.stderr)
            return None

    def rewrite_tips(
        self, label: str, context: str, tips: list[str], language: str, cfg: dict[str, Any]
    ) -> list[str] | None:
        """Rewrite rule-based coaching notes into friendly tips (text only, no images)."""
        rc = cfg["vlm_rewrite"]
        content = [{"type": "text", "text": build_tips_prompt(label, context, tips, language)}]
        text, _model, _refused = self._request(
            TIPS_SYSTEM, content, TIPS_SCHEMA, str(rc["effort"]), int(rc["max_tokens"])
        )
        if text is None:
            return None
        try:
            data = json.loads(text)
        except ValueError:
            return None
        out = data.get("tips") if isinstance(data, dict) else None
        if not isinstance(out, list) or not all(isinstance(t, str) for t in out):
            return None
        return [str(t) for t in out]


TIPS_SYSTEM = (
    "You are a friendly, encouraging surf coach. You rewrite measured coaching notes into "
    "short tips a surfer can act on in their next session."
)

TIPS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"tips": {"type": "array", "items": {"type": "string"}}},
    "required": ["tips"],
    "additionalProperties": False,
}

LANGUAGE_NAMES = {"en": "English", "es": "Spanish", "eu": "Basque", "fr": "French",
                  "pt": "Portuguese"}  # fmt: skip


def build_tips_prompt(label: str, context: str, tips: list[str], language: str) -> str:
    """Instruction for the tip rewrite: same count, same order, keep every number."""
    lang = LANGUAGE_NAMES.get(language, language)
    notes = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(tips))
    return (
        f"Manoeuvre: {label}. Context: {context}\n\n"
        f"Coaching notes measured from the video (in order):\n{notes}\n\n"
        f"Rewrite them as exactly {len(tips)} tips, in {lang}, in the same order, one per "
        "note. Each tip is one or two short sentences (at most 30 words), speaks to the "
        "surfer as 'you', and is specific and actionable. Keep every number exactly as it "
        "appears in its note (you may write the decimal point as a comma); do not add any "
        "new numbers or facts that are not in the notes. Note these are 2-D estimates from "
        "one camera, so avoid sounding more precise than the notes."
    )


def make_vlm(cfg: dict[str, Any], choice: str | None = None) -> VlmLabeller | None:
    """Build the VLM labeller, or None when disabled / not configured.

    ``SURFREAD_VLM=off`` in the environment disables it regardless of ``choice``
    (the test suite sets this so it can never upload frames).
    """
    mode = choice or str(cfg.get("enabled", "auto"))
    if mode not in ("auto", "on", "off"):
        raise ValueError(f"Unknown VLM mode: {mode!r}")
    if mode == "off" or os.environ.get("SURFREAD_VLM", "").lower() == "off":
        return None
    have_sdk = importlib.util.find_spec("anthropic") is not None
    if mode == "auto":
        has_key = bool(
            os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
        )
        if not (have_sdk and has_key):
            print(
                "note: VLM labelling skipped (set ANTHROPIC_API_KEY in .env, or pass --vlm on)",
                file=sys.stderr,
            )
            return None
    if not have_sdk:
        raise RuntimeError("VLM labelling needs the anthropic package")
    return AnthropicVlm(cfg)
