from core.mid_bridge import (
    derive_city_desert_bridge_prompt,
    inject_mid_bridge_anchor,
)


def test_dry_rural_avoids_forest_words():
    p = derive_city_desert_bridge_prompt("city", "desert", variant="dry_rural")
    assert "forest" not in p.lower()
    assert "farmland" in p.lower()
    assert "desert" in p.lower() or "sandy" in p.lower()


def test_inject_replaces_same_id():
    anchors = [
        {"id": "day_city", "position": [0, 0], "prompt": "city skyscrapers"},
        {"id": "desert_sand", "position": [4, 0], "prompt": "flat sand"},
        {"id": "mid_bridge", "position": [1, 1], "prompt": "old"},
    ]
    out = inject_mid_bridge_anchor(
        anchors,
        left_id="day_city",
        right_id="desert_sand",
        position=(2, 2),
        variant="sparse_lots",
    )
    ids = [a["id"] for a in out]
    assert ids.count("mid_bridge") == 1
    mid = next(a for a in out if a["id"] == "mid_bridge")
    assert mid["position"] == [2, 2]
    assert "warehouses" in mid["prompt"]
