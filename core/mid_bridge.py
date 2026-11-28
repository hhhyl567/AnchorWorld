"""Deterministic mid-anchor prompts between two endpoint text conditions.

The mid sentence is a real text-encoder input (not an OT token barycenter).
Place it at an interior grid cell (typically (2,2)) and keep ``cond_fusion=blend``.
"""

from __future__ import annotations

from typing import Sequence


def derive_city_desert_bridge_prompt(
    city_prompt: str,
    desert_prompt: str,
    *,
    variant: str = "dry_rural",
) -> str:
    """Build a bridge sentence from the city|desert pair only.

    ``variant``:
      - ``sparse_lots``: warehouses / vacant sandy lots (midauto v1)
      - ``dry_rural``: dry farmland + sparse low houses (closer to hand mid_rural)
    """
    _ = (city_prompt, desert_prompt)  # endpoints define the pair; template is fixed
    if variant == "sparse_lots":
        return (
            "A daytime city-to-desert transition terrain viewed from high above, "
            "sparse low-rise buildings and warehouses thinning into empty sandy lots, "
            "dusty roads and vacant dry ground, warm tan surface hugging the ground, "
            "bright clear daylight, wide aerial terrain map between downtown and desert"
        )
    if variant == "dry_rural":
        return (
            "A daytime dry transitional countryside viewed from high above, "
            "dirt roads and patchwork dry farmland fields and meadows, "
            "scattered low houses and barns thinning toward open sandy lots, "
            "warm dusty ground, bright clear daylight, "
            "wide aerial terrain map between downtown and desert"
        )
    raise ValueError(f"unknown mid-bridge variant {variant!r}")


def inject_mid_bridge_anchor(
    anchors: Sequence[dict],
    *,
    left_id: str,
    right_id: str,
    position: Sequence[int] = (2, 2),
    mid_id: str = "mid_bridge",
    variant: str = "dry_rural",
) -> list[dict]:
    """Return a copy of ``anchors`` with a derived mid anchor appended (or replaced)."""
    by_id = {a["id"]: dict(a) for a in anchors}
    if left_id not in by_id or right_id not in by_id:
        raise KeyError(f"need {left_id!r} and {right_id!r} in anchors")
    mid = {
        "id": mid_id,
        "position": [int(position[0]), int(position[1])],
        "prompt": derive_city_desert_bridge_prompt(
            by_id[left_id]["prompt"],
            by_id[right_id]["prompt"],
            variant=variant,
        ),
        "label": f"{mid_id}_{variant}",
    }
    out = [dict(a) for a in anchors if a["id"] != mid_id]
    out.append(mid)
    return out


__all__ = [
    "derive_city_desert_bridge_prompt",
    "inject_mid_bridge_anchor",
]
