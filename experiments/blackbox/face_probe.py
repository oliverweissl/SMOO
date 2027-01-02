"""Quick check for the faces from prompts: every concept once at full share from the first step, pilot faces only, no search.
Part "concepts", all blocks: the prompt without the attribute, one with its opposite, the eight best attributes of the ranking, all pairs and triples of the best four, and all conditions.
Part "groups": without, opposite and the six pairs, for one group of blocks at a time. A share of more than 1 (strength 2) was tried first and destroys the image.
Images are stored as test cases, so that vlm_judge.py can read them. Run: python face_probe.py <LoRA file> <concepts|groups> <first case> <last case> <output folder>"""

import json
import sys
from argparse import Namespace
from itertools import combinations
from pathlib import Path

import lpips
import torch
from torchvision.transforms.v2.functional import resize
from torchvision.utils import save_image

sys.path += [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent), str(Path(__file__).resolve().parents[1])]
from task_loop import Faces, Mix  # noqa: E402

OPPOSITE = {5: "A photo of a person with a bare forehead", 15: "A photo of a person with bare eyes", 16: "A photo of a clean-shaven person", 18: "A photo of a person with a natural face",
            20: "A photo of a feminine woman", 31: "A photo of a person with a serious face"}


@torch.no_grad()
def main(lora: str, part: str, first: int, last: int, out: Path) -> None:
    device, rows = torch.device("cuda:0"), []
    out.mkdir(parents=True, exist_ok=True)
    (out / "concepts.json").write_text(Path("defaults/hynea/runs/blackbox_faces_pilot/class/concepts.json").read_text())  # The ranking of the first pilot.
    task = Faces(device, 20, Namespace(space="class", lora=lora, groups=None, gamma=1.0, added=False, conditions=True, out=out))
    metric, labels, small = lpips.LPIPS(net="vgg", verbose=False).eval().to(device), list(task.CLASSES), lambda x: resize(x, [256, 256], antialias=True).clamp(0, 1) * 2 - 1
    settings = [("all", None, 1.0)] if part == "concepts" else [(f"group{g}", [g], 1.0) for g in range(4)]
    for case in range(first, last + 1):
        label = labels[case % len(labels)]
        image, y, _ = task.seed(label, torch.Generator(device).manual_seed(2 * 10**6 + case))
        best = [x for x in task.ranking[label] if x != "None"]
        pool = ["without", "opposite"] + [" and ".join(c) for c in combinations(best[:4], 2)]
        if part == "concepts":
            pool += best[:8] + [" and ".join(c) for c in combinations(best[:4], 3)] + task.CONDITIONS
        whole = {"without": "A photo of a woman" if label == 20 else "A photo of a person", "opposite": OPPOSITE[label]}
        text = task.encode([task.prompt(label)] + [whole.get(x) or task.prompt(label, x) for x in pool])
        task.text, space = text, Mix(task.render, len(pool), device)
        z = torch.zeros(len(pool), 4, len(pool), device=device)
        for j in range(len(pool)):
            z[j, :, j] = 1
        for name, task.groups, task.strength in settings:
            x = space(z.flatten(1), 20)
            score, d = task.sut(x)[:, label], torch.cat([metric(small(c), small(image).expand(len(c), -1, -1, -1)).flatten() for c in x.split(20)])
            for j, concept in enumerate(pool):
                folder = out / "images" / f"{name}_{task.strength:g}" / f"custom_class_{label}_{case * 100 + j}"
                folder.mkdir(parents=True, exist_ok=True)
                save_image(image, folder / f"origin_{label}.png")
                save_image(x[j], folder / f"taget_{label}.png")
                (folder / "stats.json").write_text(json.dumps({"origin": label, "success": bool(score[j] < 0), "lpips": d[j].item()}))
                rows.append({"case": case, "label": label, "setting": f"{name}_{task.strength:g}", "concept": concept, "id": case * 100 + j, "seed": y[label].item(), "score": score[j].item(), "lpips": d[j].item()})
        (out / f"{part}_{first}.json").write_text(json.dumps(rows))
        print(case, task.CLASSES[label], {s: sum(r["score"] < 0 for r in rows if r["case"] == case and r["setting"] == s) for s in dict.fromkeys(r["setting"] for r in rows)}, "of", len(pool), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]))
