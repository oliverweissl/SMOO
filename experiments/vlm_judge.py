"""Label kept: a vision-language model says what an image shows, without knowing the seed, the method or the expected answer. The label is kept if its answer is the
same for the seed and for the generated image. One model and one kind of question (multiple choice) for all tasks.

  ImageNet  What does this image show? Options as in the human study of GIFTbench: the class of the seed, classes that the SUT often predicts for such test cases,
            another object, no recognizable object. Classes that belong to the same broad object (evaluate.GROUPS, for example three sharks) count as the same answer.
  CelebA    Does the person have the attribute? Options: yes, no.
  Driving   Does the image show the tested object? Options: yes, no.

Every question is asked four times with the options in another order, and the probabilities of the letters are averaged. Nothing is sampled, no text has to be parsed.

Run (environment with a recent transformers): python vlm_judge.py <model> <predictions .json of sut_predictions.py> <output .json> <task>:<sut>:<method>=<folder> ...
Check on labelled CelebA photos: python vlm_judge.py <model> --check <CelebA test parquet file>
"""

import io
import json
import random
import sys
from collections import Counter
from pathlib import Path

import torch
from PIL import Image

sys.path += [str(Path(__file__).parent), str(Path(__file__).resolve().parents[1])]

OTHER, NOTHING, LETTERS, ORDERS, CLASSES = -1, -2, "ABCDEFGHIJ", 4, 8
IMAGENET = {1: "goldfish", 2: "great white shark", 3: "tiger shark", 4: "hammerhead shark", 5: "electric ray", 6: "stingray", 7: "rooster", 8: "hen",
            850: "teddy bear", 963: "pizza"}
DRIVING = {2: "car", 5: "bus", 7: "truck", 9: "traffic light", 11: "stop sign"}
CELEBA = {0: ("5_o_Clock_Shadow", "Does this person have a five o'clock shadow (light beard stubble)?"),
          5: ("Bangs", "Does this person have bangs (hair covering the forehead)?"), 13: ("Chubby", "Is this person chubby?"),
          15: ("Eyeglasses", "Is this person wearing glasses or sunglasses?"), 16: ("Goatee", "Does this person have a goatee?"),
          17: ("Gray_Hair", "Does this person have gray hair?"), 18: ("Heavy_Makeup", "Is this person wearing heavy makeup?"), 20: ("Male", "Is this person a man?"),
          21: ("Mouth_Slightly_Open", "Is this person's mouth open?"), 31: ("Smiling", "Is this person smiling?")}
YES_NO = {1: "Yes", 0: "No"}


def question(task: str, label: int) -> str:
    if task == "imagenet":
        return "What does this image show?"
    return CELEBA[label][1] if task == "celeba" else f"Is there {'an' if DRIVING[label][0] in 'aeiou' else 'a'} {DRIVING[label]} in this image?"


def class_options(key: str, predictions: dict) -> list[dict[int, str]]:
    """Options of every ImageNet test case. The frequent classes are counted over all methods, so that no method decides what the others are compared with."""
    sut, own = key.split(":")[1].replace("ablation", "default"), predictions[key]
    often = {}
    for k, p in predictions.items():
        if k.startswith(f"imagenet:{sut}:"):
            for label, seen in zip(p["label"], p["result"]):
                often.setdefault(label, Counter())[seen] += 1
    out = []
    for label, seen in zip(own["label"], own["result"]):
        classes = list(dict.fromkeys([label, seen] + [c for c, _ in sorted(often[label].items(), key=lambda x: (-x[1], x[0]))]))[:CLASSES]
        out.append({c: IMAGENET.get(c, predictions["names"][c]) for c in classes} | {OTHER: "another object", NOTHING: "no recognizable object"})
    return out


class Judge:
    def __init__(self, name: str) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(name)
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16).to("cuda:0").eval()
        self.letters = [self.processor.tokenizer.encode(c, add_special_tokens=False)[0] for c in LETTERS]

    @torch.no_grad()
    def ask(self, images: list, texts: list[str], batch: int = 24) -> torch.Tensor:
        """Probability of every letter. Every image is shown with 512 pixels, so that the size does not differ between the methods."""
        out = []
        for i in range(0, len(images), batch):
            chats = [[{"role": "user", "content": [{"type": "image", "image": x.convert("RGB").resize((512, 512), Image.BICUBIC)}, {"type": "text", "text": t}]}]
                     for x, t in zip(images[i : i + batch], texts[i : i + batch])]
            inputs = self.processor.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", padding=True).to("cuda:0")
            out.append(self.model(**inputs, logits_to_keep=1).logits[:, -1].float().softmax(-1)[:, self.letters].cpu())
        return torch.cat(out)

    def __call__(self, images: list, questions: list[str], options: list[dict[int, str]]) -> list[int]:
        """The option with the highest mean probability over the orders. With two options, both come first equally often."""
        total = [Counter() for _ in images]
        for turn in range(ORDERS):
            orders = []
            for i, o in enumerate(options):
                order = list(o)
                random.Random(f"{i}-{turn // 2}").shuffle(order)
                orders.append(order[::-1] if turn % 2 else order)
            texts = [q + "\n" + "\n".join(f"{LETTERS[n]}. {o[k]}" for n, k in enumerate(order)) + "\nAnswer with one letter only."
                     for q, o, order in zip(questions, options, orders)]
            for t, order, p in zip(total, orders, self.ask(images, texts).tolist()):
                for k, v in zip(order, p):
                    t[k] += v / ORDERS
        self.lowest = min([getattr(self, "lowest", 1.0)] + [sum(t.values()) for t in total])  # Probability of all options together, close to 1 if the question is understood.
        return [t.most_common(1)[0][0] for t in total]


def to_image(x) -> Image.Image:
    return Image.fromarray((x.permute(1, 2, 0) * 255).round().byte().numpy())


def check(judge: Judge, celeba: str) -> None:
    """How often the answer is right on 100 labelled photos with and 100 without each attribute."""
    import pyarrow.parquet as pq

    table, both = pq.read_table(celeba), []
    for label, (name, q) in CELEBA.items():
        values, right = table[name].to_pylist(), []
        for v in (True, False):
            pick = [i for i, x in enumerate(values) if bool(x) == v][:100]
            answers = judge([Image.open(io.BytesIO(table["image"][i].as_py()["bytes"])) for i in pick], [q] * len(pick), [YES_NO] * len(pick))
            right.append(sum(bool(a) == v for a in answers) / len(pick))
        both.append(sum(right) / 2)
        print(f"{name:20} present {right[0]:.2f}  absent {right[1]:.2f}  mean {both[-1]:.2f}", flush=True)
    print(f"mean {sum(both) / len(both):.3f}")


def main(model: str, *args: str) -> None:
    judge = Judge(model)
    if args[0] == "--check":
        return check(judge, args[1])
    from evaluate import read

    predictions, out, report = json.loads(Path(args[0]).read_text()), args[1], {}
    for entry in args[2:]:
        key, folder = entry.split("=", 1)
        task, cases = key.split(":")[0], read(Path(folder))
        options = class_options(key, predictions) if task == "imagenet" else [YES_NO] * len(cases)
        assert len(options) == len(cases), key
        report[key] = {k: judge([to_image(getattr(c, k)) for c in cases], [question(task, c.label) for c in cases], options) for k in ("seed", "result")} | {"label": [c.label for c in cases]}
        print(key, len(cases), "same answer", round(sum(a == b for a, b in zip(report[key]["seed"], report[key]["result"])) / len(cases), 3), flush=True)
    print("lowest probability of all options together", round(judge.lowest, 3))
    Path(out).write_text(json.dumps(report))


if __name__ == "__main__":
    main(*sys.argv[1:])
