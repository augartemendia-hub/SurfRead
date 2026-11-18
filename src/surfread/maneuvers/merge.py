"""Merge rule and VLM labels; disagreements go to a human review queue.

- both agree (same label, or same family such as top_turn/snap) with enough VLM
  confidence → ``accepted``;
- otherwise → ``needs_review`` and an entry is written to the review queue
  (``data/review_queue.jsonl`` by default);
- no VLM answer → ``rules_only`` (the rule label is kept but unconfirmed).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from surfread.maneuvers.rules import Maneuver
from surfread.maneuvers.vlm import VlmLabel


@dataclass
class MergedManeuver:
    """A manoeuvre with both opinions and the final decision."""

    rule: Maneuver
    vlm: VlmLabel | None
    label: str
    status: str  # accepted | needs_review | rules_only
    note: str
    key_frame_paths: list[Path] = field(default_factory=list)


def _family(label: str, families: dict[str, list[str]]) -> str:
    for name, members in families.items():
        if label in members:
            return name
    return label


def merge_labels(rule: Maneuver, vlm: VlmLabel | None, cfg: dict[str, Any]) -> MergedManeuver:
    """Combine the two labels for one segment."""
    mc = cfg["merge"]
    if vlm is None:
        return MergedManeuver(rule, None, rule.label, "rules_only", "no VLM label")
    families: dict[str, list[str]] = {k: list(v) for k, v in dict(mc.get("families", {})).items()}
    min_conf = float(mc["min_vlm_confidence"])
    if vlm.confidence < min_conf:
        return MergedManeuver(
            rule, vlm, rule.label, "needs_review",
            f"VLM not confident enough ({vlm.confidence:.2f} < {min_conf})",
        )  # fmt: skip
    if vlm.label == rule.label:
        return MergedManeuver(rule, vlm, rule.label, "accepted", "rules and VLM agree")
    if rule.label != "turn" and _family(vlm.label, families) == _family(rule.label, families):
        # Same family: the VLM sees the turn's shape; keep its more specific label.
        return MergedManeuver(
            rule, vlm, vlm.label, "accepted",
            f"same family ({rule.label} / {vlm.label}); using the VLM's label",
        )  # fmt: skip
    return MergedManeuver(
        rule, vlm, rule.label, "needs_review", f"rules say {rule.label}, VLM says {vlm.label}"
    )


def review_entry(video: Path, m: MergedManeuver) -> dict[str, Any]:
    """JSON-serialisable review-queue record."""
    r = m.rule
    return {
        "video": str(video),
        "start_frame": r.start,
        "peak_frame": r.peak,
        "end_frame": r.end,
        "t_start": r.features.get("t_start"),
        "t_end": r.features.get("t_end"),
        "rule_label": r.label,
        "rule_reasons": r.reasons,
        "vlm_label": m.vlm.label if m.vlm else None,
        "vlm_confidence": m.vlm.confidence if m.vlm else None,
        "vlm_reason": m.vlm.reason if m.vlm else None,
        "vlm_model": m.vlm.model if m.vlm else None,
        "note": m.note,
        "key_frames": [str(p) for p in m.key_frame_paths],
        "human_label": None,
    }


def replace_queue_entries(
    path: Path,
    video: Path,
    tipo: str,
    new: list[dict[str, Any]],
    key: tuple[str, ...],
) -> int:
    """Replace this video's entries of one ``tipo`` in the JSONL queue with ``new``.

    Entries of other videos or other types are kept; a ``human_label`` already filled
    in for an entry with the same ``key`` fields is carried over. Entries written
    before the ``tipo`` field existed count as ``"maniobra"``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    keep: list[dict[str, Any]] = []
    previous: dict[tuple[Any, ...], Any] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            if e.get("video") == str(video) and e.get("tipo", "maniobra") == tipo:
                previous[tuple(e.get(k) for k in key)] = e.get("human_label")
            else:
                keep.append(e)
    for e in new:
        e["tipo"] = tipo
        e["human_label"] = previous.get(tuple(e.get(k) for k in key))
    with path.open("w", encoding="utf-8") as f:
        for e in keep + new:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    return len(new)


def update_review_queue(path: Path, video: Path, merged: list[MergedManeuver]) -> int:
    """Replace this video's manoeuvre-label disagreements in the review queue."""
    new = [review_entry(video, m) for m in merged if m.status == "needs_review"]
    return replace_queue_entries(path, video, "maniobra", new, ("start_frame", "end_frame"))
