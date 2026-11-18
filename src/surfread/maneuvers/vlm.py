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

    def label(self, images: list[bytes], context: str) -> VlmLabel | None:
        """Send the key frames and return the parsed label (None on API errors)."""
        import anthropic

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
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": int(self.cfg["max_tokens"]),
            "system": SYSTEM,
            "messages": [{"role": "user", "content": content}],
            "output_config": {
                "effort": str(self.cfg["effort"]),
                "format": {"type": "json_schema", "schema": SCHEMA},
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
            return None
        except anthropic.RateLimitError as exc:
            print(f"warning: VLM rate limited ({exc.message})", file=sys.stderr)
            return None
        except anthropic.APIStatusError as exc:
            print(
                f"warning: VLM request failed ({exc.status_code}: {exc.message})", file=sys.stderr
            )
            return None
        if resp.stop_reason == "refusal":
            return VlmLabel("other", 0.0, "the model declined to label these frames", resp.model)
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if text is None:
            return None
        try:
            return parse_answer(text, str(resp.model))
        except (ValueError, TypeError) as exc:
            print(f"warning: VLM answer not valid JSON ({exc})", file=sys.stderr)
            return None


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
