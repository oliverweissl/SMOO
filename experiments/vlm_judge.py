"""Label kept: a vision-language model says for every test case whether the image still shows what the seed was made for. One model, one kind of question for
all tasks. The answer is "yes" if the model gives "Yes" a higher probability than "No", so nothing is sampled and no text has to be parsed.

  ImageNet  Does the image show the class of the seed?
  CelebA    Does the face still have the value of the attribute that the SUT predicted for the seed?
  Driving   Does the image show the tested object?

Run (environment with a recent transformers): python vlm_judge.py <model> <output .json> <task>:<name>=<folder> ...
Check of the judge on labelled images: python vlm_judge.py <model> <output .json> --check <CelebA test parquet folder> <ImageNet folder> <Driving folder>
"""

import io
import json
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path += [str(Path(__file__).parent), str(Path(__file__).resolve().parents[1])]

IMAGENET = {1: "goldfish", 2: "great white shark", 3: "tiger shark", 4: "hammerhead shark", 5: "electric ray", 6: "stingray", 7: "rooster", 8: "hen",
            850: "teddy bear", 963: "pizza"}
DRIVING = {2: "car", 5: "bus", 7: "truck", 9: "traffic light", 11: "stop sign"}
CELEBA = {0: ("5_o_Clock_Shadow", "Does this person have a five o'clock shadow (light beard stubble)?"),
          5: ("Bangs", "Does this person have bangs (hair covering the forehead)?"), 13: ("Chubby", "Is this person chubby?"),
          15: ("Eyeglasses", "Is this person wearing eyeglasses?"), 16: ("Goatee", "Does this person have a goatee?"),
          17: ("Gray_Hair", "Does this person have gray hair?"), 18: ("Heavy_Makeup", "Is this person wearing heavy makeup?"), 20: ("Male", "Is this person a man?"),
          21: ("Mouth_Slightly_Open", "Is this person's mouth open?"), 31: ("Smiling", "Is this person smiling?")}


def question(task: str, label: int) -> str:
    if task == "celeba":
        return CELEBA[label][1]
    name = (IMAGENET if task == "imagenet" else DRIVING)[label]
    article = "an" if name[0] in "aeiou" else "a"
    return f"Does this image show {article} {name}?" if task == "imagenet" else f"Is there {article} {name} in this image?"


class Judge:
    def __init__(self, name: str) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(name)
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16).to("cuda:0").eval()
        ids = lambda words: sorted({self.processor.tokenizer.encode(w, add_special_tokens=False)[0] for w in words})
        self.yes, self.no = ids(["Yes", "yes", " Yes"]), ids(["No", "no", " No"])

    @torch.no_grad()
    def __call__(self, images: list, questions: list[str], batch: int = 32) -> list[float]:
        """Probability of yes among yes and no. Every image is shown with 512 pixels, so that the size does not differ between the methods."""
        out = []
        for i in range(0, len(images), batch):
            chats = [[{"role": "user", "content": [{"type": "image", "image": x.convert("RGB").resize((512, 512), Image.BICUBIC)},
                                                   {"type": "text", "text": q + " Answer with yes or no only."}]}]
                     for x, q in zip(images[i : i + batch], questions[i : i + batch])]
            inputs = self.processor.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", padding=True).to("cuda:0")
            p = self.model(**inputs, logits_to_keep=1).logits[:, -1].float().softmax(-1)
            yes, no = p[:, self.yes].sum(1), p[:, self.no].sum(1)
            self.lowest = min(getattr(self, "lowest", 1.0), (yes + no).min().item())  # Probability left for yes and no together, close to 1 if the question is understood.
            out += (yes / (yes + no)).tolist()
        return out


def to_image(x) -> Image.Image:
    return Image.fromarray((x.permute(1, 2, 0) * 255).round().byte().numpy())


def check(judge: Judge, celeba: Path, imagenet: Path, driving: Path) -> dict:
    """Share of correct answers on images whose content is known: labelled CelebA photos, and unchanged seeds with their own and with every other class."""
    import pyarrow.parquet as pq
    from evaluate import read

    table, report = pq.read_table(sorted(celeba.glob("test-*.parquet"))[0]), {}
    for label, (name, q) in CELEBA.items():
        values, pick = torch.tensor(table[name].to_pylist()), []
        for v in (True, False):
            pick += (values == v).nonzero()[:, 0][:100].tolist()
        p, truth = torch.tensor(judge([Image.open(io.BytesIO(table["image"][i].as_py()["bytes"])) for i in pick], [q] * len(pick))), values[pick]
        answers = p > 0.5  # Separation: how often a face with the attribute gets a higher value than one without it (1 is perfect, 0.5 is chance).
        report[f"celeba {name}"] = {"separation": (p[truth][:, None] > p[~truth][None]).float().mean().item(),
                                    "yes when present": answers[truth].float().mean().item(), "no when absent": (~answers[~truth]).float().mean().item()}
    for task, folder, names in (("imagenet", imagenet, IMAGENET), ("driving", driving, DRIVING)):
        cases = [c for c in read(folder)]
        for label in names:
            answers = torch.tensor(judge([to_image(c.seed) for c in cases], [question(task, label)] * len(cases))) > 0.5
            own = torch.tensor([c.label == label for c in cases])
            wrong = {}
            for c, a in zip(cases, answers.tolist()):
                if a and c.label != label:
                    wrong[names[c.label]] = wrong.get(names[c.label], 0) + 1
            report[f"{task} {names[label]}"] = {"yes when present": answers[own].float().mean().item(), "yes for other classes": wrong}
    return report


def main(model: str, out: str, args: list[str]) -> None:
    judge = Judge(model)
    if args[0] == "--check":
        report = check(judge, *map(Path, args[1:4]))
        for k, v in report.items():
            print(k, v)
    else:
        from evaluate import read

        report = {}
        for entry in args:
            key, folder = entry.split("=", 1)
            task, cases = key.split(":")[0], read(Path(folder))
            questions = [question(task, c.label) for c in cases]
            report[key] = {k: judge([to_image(getattr(c, k)) for c in cases], questions) for k in ("seed", "result")} | {"label": [c.label for c in cases]}
            print(key, len(cases), {k: round(sum(p > 0.5 for p in report[key][k]) / len(cases), 3) for k in ("seed", "result")}, flush=True)
    print("lowest probability of yes and no together", round(judge.lowest, 3))
    Path(out).write_text(json.dumps(report))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
