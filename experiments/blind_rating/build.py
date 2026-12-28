"""Build the blind rating page: HyNeA against the version that optimizes the starting noise, on the same test cases.

Pairs where one version missed the target or both images are the same are left out. The page only holds opaque image
names; which image belongs to which version is written to key.json, which must not be published.
"""

import base64
import io
import json
import secrets
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RUNS, OUT = ROOT / "defaults/hynea/runs", ROOT / "defaults/hynea/runs/blind_rating"
NAMES = {1: "goldfish", 2: "great white shark", 3: "tiger shark", 4: "hammerhead shark", 5: "electric ray",
         6: "stingray", 7: "rooster", 8: "hen", 850: "teddy bear", 963: "pizza"}


def load(arm: str) -> dict:
    cases = {}
    for path in RUNS.glob(f"hynea_custom_ablation_{arm}/*/stats.json"):
        s = json.loads(path.read_text())
        image = Image.open(next(path.parent.glob("taget*.png"))).convert("RGB")
        cases[s["class_id"], s["sample_idx"]] = (s["success"], image)
    return cases


if __name__ == "__main__":
    assert not (OUT / "key.json").exists(), "A key exists already, rebuilding would invalidate collected ratings."
    OUT.mkdir(parents=True, exist_ok=True)
    arms, pairs, images, key = {a: load(a) for a in ("none", "noise")}, [], {}, {}
    for case in sorted(arms["none"]):
        (ok_a, a), (ok_b, b) = arms["none"][case], arms["noise"][case]
        difference = np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)).mean()
        if not (ok_a and ok_b) or difference < 1:  # Of 255: solved in the first step, before any change.
            continue
        ids = {arm: secrets.token_hex(5) for arm in arms}
        for arm, image in (("none", a), ("noise", b)):
            image.save(buffer := io.BytesIO(), "JPEG", quality=95, subsampling=0)
            images[ids[arm]] = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
        pair = secrets.token_hex(4)
        pairs.append({"id": pair, "name": NAMES[case[0]], "images": sorted(ids.values())})
        key[pair] = {"class_id": case[0], "sample_idx": case[1], **{ids[arm]: arm for arm in arms}}
    pairs.sort(key=lambda p: p["id"])  # Random ids, so this hides the case order.
    page = (Path(__file__).parent / "page.html").read_text()
    page = page.replace("/*PAIRS*/[]", json.dumps(pairs))
    page = page.replace("/*IMAGES*/{}", json.dumps(images, sort_keys=True, indent=0))
    (OUT / "index.html").write_text(page)
    (OUT / "key.json").write_text(json.dumps(key, indent=1))
    print(len(pairs), "pairs in", OUT)
