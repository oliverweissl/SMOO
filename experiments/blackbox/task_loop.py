"""Version 5 for CelebA and Driving. Search, budget, phases and ablations are those of boundary_loop.py, only the mixed concept differs.

ImageNet mixes class embeddings. The other two generators have no class input, so the mix uses what steers them:
  driving  Text prompt (Stable Diffusion 1.5 with a segmentation ControlNet). Mixed with prompts of four other objects and four conditions.
           The segmentation map is never changed. Failure: none of the five most confident candidates of YOLOv8 shows the tested object.
  celeba   Features of the bottleneck and the deepest down blocks of the unconditional U-Net. Final setting (--gamma 2 --own --level 2): eight attribute directions,
           each the mean feature difference between generated faces with and without an attribute according to the SUT. One is that of the tested attribute.
           Without --gamma: mixed with the features of eight other generated faces for which the SUT predicts the opposite value.
           The faces come from one bank that is generated once. Failure: the predicted attribute value changes.
"""

import argparse
import json
import sys
from pathlib import Path
from time import time

import torch

sys.path += [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent), str(Path(__file__).resolve().parents[1])]
from boundary_loop import Search  # noqa: E402
from steering import ConvexMix, to_8bit  # noqa: E402

STEPS = 50


class Mix(ConvexMix):
    """The allowed weights of ConvexMix with a render function of the task: render(share per phase and concept, first step)."""

    def __init__(self, render, concepts: int, device, phases=(0, 4, 8, 14)) -> None:
        self.render, self.basis, self.phases, self.k = render, torch.zeros(concepts, 1, device=device), phases, concepts * len(phases)

    def __call__(self, z, batch):
        w = z.view(len(z), len(self.phases), -1)
        assert w.min() >= 0 and w.sum(-1).max() <= 1.001, "Not a mix, call project first."
        used = (w.sum(-1) > 0).float()
        first, out = torch.where(used.any(1), used.argmax(1), len(self.phases) - 1), [None] * len(z)
        for f in first.unique().tolist():
            for idx in (first == f).nonzero()[:, 0].split(batch):
                images = self.render(lambda i: w[idx][:, sum(i >= p for p in self.phases) - 1], len(idx), self.phases[f])
                for j, x in zip(idx.tolist(), images):
                    out[j] = x
        return torch.stack(out)


class TaskSearch(Search):
    """Search with the failure condition of the task."""

    def __init__(self, *args, gain, **kwargs):
        self.gain = gain
        super().__init__(*args, **kwargs)

    def copy(self):
        other = super().copy()
        other.__class__ = TaskSearch
        return other


class Driving:
    CLASSES = {2: "car", 5: "bus", 7: "truck", 9: "traffic light", 11: "stop sign"}
    PROMPT = "A photorealistic urban traffic scene with {}, {}, featuring a {}"
    OBJECTS, CLEAR = "cars, traffic lights, and stop signs", "clear skies, daytime"
    CONDITIONS = ["night, street lights", "dense fog", "heavy rain, wet road", "heavy snowfall"]
    # Other objects that can stand at the same place of the segmentation map.
    OTHERS = {2: ["truck", "bus", "motorcycle", "train"], 5: ["truck", "train", "car", "van"], 7: ["bus", "car", "train", "van"],
              9: ["street lamp", "stop sign", "parking meter", "advertising column"], 11: ["traffic light", "street lamp", "parking meter", "round traffic sign"]}
    NEGATIVE = "blurry, distorted, ugly, low quality, cartoon, sketch"

    def __init__(self, device, batch, args):
        from diffusers import ControlNetModel, DDIMScheduler, StableDiffusionControlNetPipeline
        from ultralytics import YOLO

        self.device, self.batch, self.guidance = device, batch, 5.0  # 9 gives oversaturated scenes.
        net = ControlNetModel.from_pretrained("models/generators/fortuna/controlnet_segmentation", torch_dtype=torch.float16)
        self.pipe = StableDiffusionControlNetPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", controlnet=net, torch_dtype=torch.float16,
                                                                      safety_checker=None).to(device)
        # DDIM has no memory of earlier steps, so generation can start again from any step of the seed.
        self.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.scheduler.set_timesteps(STEPS, device=device)
        self.model = YOLO("yolov8n.pt").model.to(device).eval()
        self.maps = sorted(Path("_data_semantics/training/semantic_rgb").glob("*.png"))

    def encode(self, prompts):
        return self.pipe.encode_prompt(prompts, self.device, 1, True, [self.NEGATIVE] * len(prompts))

    def control(self, file):
        import numpy as np
        from PIL import Image

        image = Image.open(file).convert("RGB")
        width = int(image.width * 512 / image.height)
        left = (width - 512) // 2
        image = image.resize((width, 512), Image.LANCZOS).crop((left, 0, left + 512, 512))
        return torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].half().to(self.device) / 255

    @torch.no_grad()
    def sample(self, x, text, start=0, states=None):
        """text(i) returns the prompt embeddings of step i."""
        n = len(x)
        control, negative = self.map.expand(2 * n, -1, -1, -1), self.negative.expand(n, -1, -1)
        for i, t in enumerate(self.scheduler.timesteps):
            if i < start:
                continue
            if states is not None:
                states.append(x)
            both, e = torch.cat([x, x]), torch.cat([negative, text(i)])
            down, mid = self.pipe.controlnet(both, t, encoder_hidden_states=e, controlnet_cond=control, return_dict=False)
            v = self.pipe.unet(both, t, encoder_hidden_states=e, down_block_additional_residuals=down, mid_block_additional_residual=mid, return_dict=False)[0]
            null, cond = v.chunk(2)
            x = self.scheduler.step(null + self.guidance * (cond - null), t, x, return_dict=False)[0]
        return torch.cat([to_8bit(self.pipe.vae.decode(c / self.pipe.vae.config.scaling_factor, return_dict=False)[0].float() * 0.5 + 0.5) for c in x.split(4)])

    @torch.no_grad()
    def sut(self, x):
        """Class confidences of the five most confident candidates [N, 5 * 80]."""
        out = torch.cat([self.model(c)[0][:, 4:84] for c in x.split(self.batch)])
        top = out.max(1).values.topk(5).indices
        return out.gather(2, top[:, None].expand(-1, 80, -1)).transpose(1, 2).flatten(1)

    def gain(self, label):
        def f(l):  # Positive if every one of the five candidates shows another class.
            conf = l.view(len(l), 5, 80)
            others = conf.clone()
            others[..., label] = -1
            return (others.max(-1).values - conf[..., label]).min(1).values

        return f

    def seed(self, label, gen):
        name = self.CLASSES[label]
        self.concepts = [*self.OTHERS[label], *self.CONDITIONS]
        prompts = [self.PROMPT.format(self.OBJECTS, c, name) for c in [self.CLEAR]] + [
            self.PROMPT.format(self.OBJECTS.replace(name, o), self.CLEAR, o) for o in self.OTHERS[label]] + [
            self.PROMPT.format(self.OBJECTS, c, name) for c in self.CONDITIONS]
        with torch.no_grad():
            text, negative = self.encode(prompts)
        self.text, self.negative = text, negative[:1]
        for trials in range(1, 101):
            self.map = self.control(self.maps[torch.randint(len(self.maps), (1,), generator=gen, device=self.device).item()])
            noise, self.states = torch.randn(1, 4, 64, 64, generator=gen, device=self.device).half(), []
            image = self.sample(noise, lambda i: text[:1], states=self.states)
            y = self.sut(image)
            if (y.view(5, 80).argmax(1) == label).any():
                return image, y[0], trials
        return None

    def render(self, weights, n, start):
        def text(i):
            w = weights(i).half()
            return self.text[:1] * (1 - w.sum(1))[:, None, None] + torch.einsum("nc,ctd->ntd", w, self.text[1:])

        return self.sample(self.states[start].expand(n, -1, -1, -1), text, start)


class CelebA:
    # Eyeglasses, Smiling and Bangs are the attributes GIFTbench supports. The others can be judged by a vision-language model (vlm_judge.py) and are not too rare.
    CLASSES = {0: "5_o_Clock_Shadow", 17: "Gray_Hair", 21: "Mouth_Slightly_Open", 13: "Chubby", 15: "Eyeglasses", 16: "Goatee", 18: "Heavy_Makeup", 20: "Male", 31: "Smiling",
               5: "Bangs"}
    BIN = 5  # Directions are averaged over this many consecutive steps.

    def __init__(self, device, batch, args):
        from diffusers import DDIMScheduler

        from models.predictors.load import load_celeba_classifier
        from src.manipulator.diffusion_manipulator._load_models import load_ldm_celebhq

        self.device, self.batch, self.same, self.gamma, self.own = device, batch, args.same, args.gamma, args.own
        self.unet, self.vae, scheduler = load_ldm_celebhq(device)
        self.scheduler = DDIMScheduler.from_config(scheduler.config)
        self.scheduler.set_timesteps(STEPS, device=device)
        self.model, self.change = load_celeba_classifier().eval().to(device), None
        self.fixed = getattr(args, "fixed", None)
        self.free = getattr(args, "free", False)
        self.blend = getattr(args, "space", "class") == "blend"
        assert not self.blend or self.gamma, "Mixing latents needs the attribute directions (--gamma)."
        self.groups = getattr(args, "groups", None)  # Only the hooks with these numbers steer, None: all. With level 3: 0 to 2 are the down blocks from -3 to -1, 3 is the bottleneck.
        blocks = [*self.unet.down_blocks[-args.level :], self.unet.mid_block] if args.level else [self.unet.mid_block]
        for j, block in enumerate(blocks):
            block.register_forward_hook(lambda m, i, o, j=j: self.hook(j, o))
        gen = torch.Generator(device).manual_seed(777)  # The bank uses its own seeds, no test case shares them.
        self.noise = torch.randn(args.bank, 3, 64, 64, generator=gen, device=device)
        cache = Path(args.out) / f"bank_{args.bank}.pt"
        if not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(torch.cat([self.sut(self.sample(x)) for x in self.noise.split(16)]).cpu(), cache)
        self.bank_logits = torch.load(cache, weights_only=True).to(device)
        if self.gamma:
            self.build_directions(cache.with_name(f"directions_{args.bank}_{args.level}{'_own' if args.own else ''}.pt"))

    def choose_attributes(self, label, value):
        """The eight other attributes that move the logit of the tested one most toward its other value, among the faces that all have the tested value.
        The tested attribute is thus constant in every direction. Attributes that nearly coincide with it (|r| > 0.5) are left out."""
        p = (self.bank_logits > 0).float()
        r, found = torch.corrcoef(p.T)[label].nan_to_num(1.0), []
        for group in ((p[:, label] == value), torch.ones(len(p), dtype=torch.bool, device=p.device)):  # All faces only if too few have the tested value.
            for a in range(40):
                has, not_ = group & (p[:, a] == 1), group & (p[:, a] == 0)
                if a == label or r[a].abs() > 0.5 or min(has.sum(), not_.sum()) < 16 or a in [f[1] for f in found]:
                    continue
                effect = (self.bank_logits[has, label].mean() - self.bank_logits[not_, label].mean()).item() * (-1 if value else 1)
                weight = has / has.sum() - not_ / not_.sum()
                found.append((abs(effect), a, weight if effect > 0 else -weight, "+" if effect > 0 else "-"))
            if len(found) >= 8:
                break
        found = sorted(found, key=lambda f: -f[0])
        if self.own:  # The direction of the tested attribute itself, toward its other value, and the seven others with the largest effect.
            other, same = p[:, label] != value, p[:, label] == value
            found.insert(0, (0.0, label, other / other.sum() - same / same.sum(), "-" if value else "+"))
        return found[:8]

    def build_directions(self, file):
        """Mean difference of the features between faces with and without an attribute, for every tested attribute and value. One pass over the bank."""
        self.chosen = {(c, v): self.choose_attributes(c, v) for c in self.CLASSES for v in (0, 1)}
        self.index = {k: i for i, k in enumerate(self.chosen)}
        if not file.exists():
            weights, total = torch.stack([f[2] for k in self.chosen for f in self.chosen[k]]).float(), {}
            for idx in torch.arange(len(self.noise), device=self.device).split(16):

                def add(key, h, w=weights[:, idx] / self.BIN):
                    total[self.step // self.BIN, key] = total.get((self.step // self.BIN, key), 0) + torch.tensordot(w, h.float(), 1)
                    return h

                self.sample(self.noise[idx], add)
            torch.save({k: v.half().cpu() for k, v in total.items()}, file)
        self.directions = torch.load(file, weights_only=True)

    def hook(self, j, out):
        """Applies change to every feature map a block passes on (down blocks also return their skip connections)."""
        if self.change is None or (self.groups is not None and j not in self.groups):
            return out
        if torch.is_tensor(out):
            return self.change((j, 0), out)
        hidden, skips = out
        skips = tuple(self.change((j, 1 + i), h) for i, h in enumerate(skips))
        return skips[-1], skips  # The last skip connection is the output of the block.

    @torch.no_grad()
    def sample(self, x, change=None, start=0, states=None):
        for i, t in enumerate(self.scheduler.timesteps):
            if i < start:
                continue
            if states is not None:
                states.append(x)
            self.step, self.change = i, change
            with torch.autocast("cuda", torch.bfloat16):
                v = self.unet(x, t, return_dict=False)[0]
            x = self.scheduler.step(v.float(), t, x, eta=0.0, return_dict=False)[0]
        self.change = None
        return torch.cat([to_8bit(self.vae.decode(c, return_dict=False)[0] * 0.5 + 0.5) for c in x.split(8)])

    @torch.no_grad()
    def sut(self, x):
        return torch.cat([self.model(c) for c in x.split(self.batch)])

    def gain(self, label):
        sign = self.sign
        return lambda l: -sign * l[:, label]

    def seed(self, label, gen):
        self.states = []
        image = self.sample(torch.randn(1, 3, 64, 64, generator=gen, device=self.device), states=self.states)
        y = self.sut(image)[0]
        self.sign = 1 if y[label] > 0 else -1
        # Of the faces with the opposite prediction, the more confident half (at least eight), and of these the eight most similar in all other attributes.
        # If fewer than eight faces have the opposite prediction, those closest to it fill up.
        other = torch.arange(40, device=self.device) != label
        distance = (self.bank_logits[:, other] - y[other]).norm(dim=1)
        opposite = self.sign * self.bank_logits[:, label]
        clear = opposite.argsort()[: max(8, int((opposite < 0).sum()) // 2)]
        order = clear[torch.where(opposite < 0, distance, 1e3 + opposite)[clear].argsort()[:8]]
        if self.same:  # Faces with the same prediction as the seed: the 32 closest to the decision boundary, and of these the eight most similar ones.
            near = torch.where(opposite > 0, opposite, 1e3).argsort()[:32]
            order = near[distance[near].argsort()[:8]]
        if self.gamma:
            k = (label, int(y[label] > 0))
            i = 8 * self.index[k]
            self.concepts, self.donors = [f[3] + str(f[1]) for f in self.chosen[k]], {n: v[i : i + 8].to(self.device) for n, v in self.directions.items()}
            if self.fixed:  # The tested attribute must not be what changes: its direction is no concept, and with "clean" the others do not contain any of it.
                self.concepts = self.concepts[1:]
                for n, v in self.donors.items():
                    own, others = v[0].flatten().float(), v[1:].flatten(1).float()
                    if self.fixed == "clean":
                        others = others - (others @ own / own.dot(own).clamp_min(1e-12))[:, None] * own
                    self.donors[n] = others.view_as(v[1:]).half()
            if self.blend:  # The latents that the noise of the seed reaches before every step if one concept is applied at full share from the first step on.
                self.reached, full = [], torch.eye(len(self.concepts), device=self.device)
                self.steer(lambda i: full, self.states[0].expand(len(full), -1, -1, -1), states=self.reached)
            return image, y, 1
        self.concepts, self.donors = order.tolist(), {}

        def keep(key, h):
            self.donors[self.step, key] = h.half()
            return h

        self.sample(self.noise[order], keep)
        return image, y, 1

    def render(self, weights, n, start):
        if self.blend:
            w = weights(start)
            x = self.states[start] * (1 - w.sum(1))[:, None, None, None] + torch.einsum("nc,cdhw->ndhw", w.to(self.states[start]), self.reached[start])
            return self.sample(x, None, start)
        return self.steer(weights, self.states[start].expand(n, -1, -1, -1), start)

    def steer(self, weights, x, start=0, states=None):
        def change(key, h):
            w = weights(self.step).to(h)
            if self.gamma:  # The length of the features stays that of the seed.
                moved = h + self.gamma * torch.einsum("nc,cdhw->ndhw", w, self.donors[self.step // self.BIN, key].to(h))
                if self.free:  # Exactly the mix of the other tasks: (1 - sum w) h + sum w (h + gamma d).
                    return moved
                return moved * (h.flatten(1).norm(dim=1) / moved.flatten(1).norm(dim=1))[:, None, None, None]
            donors = self.donors[self.step, key].to(h)
            mixed = h * (1 - w.sum(1))[:, None, None, None] + torch.einsum("nc,cdhw->ndhw", w, donors)
            # The mean of two feature maps is shorter than either. Without the length of the mix the image loses contrast.
            size = h.flatten(1).norm(dim=1) * (1 - w.sum(1)) + w @ donors.flatten(1).norm(dim=1)
            return mixed * (size / mixed.flatten(1).norm(dim=1))[:, None, None, None]

        return self.sample(x, change, start, states)


class Faces:
    """Faces from a text prompt: Stable Diffusion 1.5 with the CelebA LoRA of GIFTbench. Same SUT as CelebA, same mixes as Driving.

    The prompt of the seed names the tested attribute, and a seed is only used if the SUT sees it. Seven concepts keep the attribute and add another one,
    the eighth one leaves it out. The seven are those that lower the score of the SUT most on average, measured once on faces of their own."""

    TESTED = {5: "bangs", 15: "eyeglasses", 16: "a goatee", 18: "heavy makeup", 20: None, 31: "a smiling face"}
    CLASSES = {5: "Bangs", 15: "Eyeglasses", 16: "Goatee", 18: "Heavy_Makeup", 20: "Male", 31: "Smiling"}
    POOL = ["gray hair", "blond hair", "black hair", "curly hair", "a bald head", "bangs", "a hat", "eyeglasses", "earrings", "a necktie", "a beard", "a mustache", "heavy makeup",
            "red lipstick", "pale skin", "a big nose", "narrow eyes", "a chubby face", "an open mouth", "wrinkles", "a smiling face"]
    CONDITIONS = ["in dim light", "in bright backlight", "in the harsh light of a flash", "in colorful stage light", "in profile view", "looking down", "with the head tilted", "behind a microphone",
                  "with a hand in front of the face", "with hair covering the face", "in the rain"]  # Used with --conditions, they leave the tested attribute as it is.
    GROUPS = [("down_blocks.0", "down_blocks.1"), ("down_blocks.2", "mid_block"), ("up_blocks.1",), ("up_blocks.2", "up_blocks.3")]  # Blocks with a text input, in the order of the network.
    LEFT_OUT = {5: ["a bald head"], 16: ["a beard", "a mustache"], 18: ["red lipstick"], 31: ["an open mouth"]}  # Would change the tested attribute itself.
    NEGATIVE = "blurry, distorted, cartoon, sketch"
    BANK = 8

    def __init__(self, device, batch, args):
        from diffusers import DDIMScheduler, StableDiffusionPipeline

        from models.predictors.load import load_celeba_classifier

        self.device, self.batch, self.guidance, self.blend = device, batch, 5.0, args.space == "blend"
        self.pipe = StableDiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16, safety_checker=None).to(device)
        self.pipe.load_lora_weights(args.lora)
        self.pipe.fuse_lora()
        self.groups, self.strength, self.added, self.swap = args.groups, args.gamma or 1.0, args.added, None
        self.pool = self.POOL + (self.CONDITIONS if args.conditions else [])
        for name, module in self.pipe.unet.named_modules():
            if name.endswith("attn2"):
                group = next(g for g, blocks in enumerate(self.GROUPS) if name.startswith(blocks))
                module.register_forward_pre_hook(lambda m, a, k, g=group: (a, {**k, "encoder_hidden_states": self.swap}) if self.swap is not None and g in self.groups else None, with_kwargs=True)
        self.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.scheduler.set_timesteps(STEPS, device=device)
        self.model = load_celeba_classifier().eval().to(device)
        cache = Path(args.out) / "concepts.json"
        if not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({label: self.rank(label) for label in self.CLASSES}, indent=1))
        self.ranking = {int(k): v for k, v in json.loads(cache.read_text()).items()}

    def prompt(self, label, extra=None):
        who = "A photo of a man" if label == 20 else "A photo of a person"
        parts = [x for x in (self.TESTED[label], extra) if x]
        if extra in self.CONDITIONS:
            return who + (f" with {self.TESTED[label]}" if self.TESTED[label] else "") + ", " + extra
        return who + (" with " + " and ".join(parts) if parts else "")

    def encode(self, prompts):
        with torch.no_grad():
            text, negative = self.pipe.encode_prompt(prompts, self.device, 1, True, [self.NEGATIVE] * len(prompts))
        self.negative = negative[:1]
        return text

    def rank(self, label):
        """Mean score of the SUT for the tested attribute with every further attribute, lowest first. The noises are not used by any test case."""
        noise = torch.randn(self.BANK, 4, 64, 64, generator=torch.Generator(self.device).manual_seed(777), device=self.device).half()
        pool = [None] + [x for x in self.pool if x != self.TESTED[label] and x not in self.LEFT_OUT.get(label, [])]
        text, score = self.encode([self.prompt(label, x) for x in pool]), {}
        for x, e in zip(pool, text):
            score[str(x)] = self.sut(self.sample(noise, lambda i: e.expand(len(noise), -1, -1)))[:, label].mean().item()
        print(self.CLASSES[label], {k: round(v, 1) for k, v in sorted(score.items(), key=lambda s: s[1])}, flush=True)
        return dict(sorted(score.items(), key=lambda s: s[1]))

    @torch.no_grad()
    def sample(self, x, text, start=0, states=None, mixed=False):
        negative = self.negative.expand(len(x), -1, -1)
        for i, t in enumerate(self.scheduler.timesteps):
            if i < start:
                continue
            if states is not None:
                states.append(x)
            given = torch.cat([negative, text(i)])
            if self.groups and mixed:  # Only the selected blocks receive the mix, the others keep the prompt of the seed.
                self.swap, given = given, torch.cat([negative, self.text[:1].expand(len(x), -1, -1)])
            null, cond = self.pipe.unet(torch.cat([x, x]), t, encoder_hidden_states=given, return_dict=False)[0].chunk(2)
            self.swap = None
            x = self.scheduler.step(null + self.guidance * (cond - null), t, x, return_dict=False)[0]
        return torch.cat([to_8bit(self.pipe.vae.decode(c / self.pipe.vae.config.scaling_factor, return_dict=False)[0].float() * 0.5 + 0.5) for c in x.split(4)])

    @torch.no_grad()
    def sut(self, x):
        return torch.cat([self.model(c) for c in x.split(self.batch)])

    def gain(self, label):
        return lambda l: -l[:, label]

    def seed(self, label, gen):
        ranked = [x for x in self.ranking[label] if x != "None"]
        self.concepts = ranked[:8] if self.added else ["without"] + ranked[:7]
        without = "A photo of a woman" if label == 20 else "A photo of a person"
        self.text = self.encode([self.prompt(label)] + [without if x == "without" else self.prompt(label, x) for x in self.concepts])
        for trials in range(1, 101):
            noise, self.states = torch.randn(1, 4, 64, 64, generator=gen, device=self.device).half(), []
            image = self.sample(noise, lambda i: self.text[:1], states=self.states)
            y = self.sut(image)
            if y[0, label] > 0:
                if self.blend:
                    self.reached = []
                    self.sample(noise.expand(8, -1, -1, -1), lambda i: self.text[1:], states=self.reached)
                return image, y[0], trials
        return None

    def render(self, weights, n, start):
        if self.blend:
            w = weights(start).half()
            x = self.states[start] * (1 - w.sum(1))[:, None, None, None] + torch.einsum("nc,cdhw->ndhw", w, self.reached[start])
            return self.sample(x, lambda i: self.text[:1].expand(n, -1, -1), start)

        def text(i):
            w = weights(i).half() * self.strength
            return self.text[:1] * (1 - w.sum(1))[:, None, None] + torch.einsum("nc,ctd->ntd", w, self.text[1:])

        return self.sample(self.states[start].expand(n, -1, -1, -1), text, start, mixed=True)


TASKS = {"faces": (Faces, "hynea_custom_binary", 20), "driving": (Driving, "hynea_custom_yolo", 10), "celeba": (CelebA, "hynea_custom_binary", 20)}


def main(args):
    import lpips
    from torchvision.transforms.v2.functional import resize
    from torchvision.utils import save_image

    device, (Task, folder_name, batch) = torch.device("cuda:0"), TASKS[args.task]
    task, out, metric = Task(device, batch, args), Path(args.out), lpips.LPIPS(net="vgg", verbose=False).eval().to(device)
    labels = list(task.CLASSES)
    small = lambda x: resize(x, [256, 256], antialias=True).clamp(0, 1) * 2 - 1

    for case in args.cases:
        label = labels[case % len(labels)]
        found = task.seed(label, torch.Generator(device).manual_seed(args.seed_base + case))
        if found is None:
            print(f"No valid seed for {label}.", flush=True)
            continue
        image, y, trials = found
        space = Mix(task.render, len(task.concepts), device, tuple(args.phases))

        @torch.no_grad()
        def probe(z):
            x = space(z, batch)
            return x, task.sut(x), torch.cat([metric(small(c), small(image).expand(len(c), -1, -1, -1)).flatten() for c in x.split(20)])

        if args.grid:  # Every concept from two start steps at three shares, to look at.
            z = torch.zeros(24, 4, 8, device=device)
            for i in range(24):
                z[i, 1 if args.grid == 1 else 0 :, i // 3] = (0.35, 0.7, 1.0)[i % 3]
            x, l, d = probe(z.flatten(1))
            flips = (task.gain(label)(l) > 0).tolist()
            out.mkdir(parents=True, exist_ok=True)
            save_image(torch.cat([small(image), small(x)]) * 0.5 + 0.5, out / f"grid_{args.task}_{case}.jpg", nrow=5, padding=4, pad_value=1)
            print(case, task.CLASSES[label], "flips", [int(f) for f in flips], "lpips", [round(v, 2) for v in d.tolist()], flush=True)
            continue
        for method in args.methods:
            folder = out / method / "runs" / folder_name / f"custom_class_{label}_{case}"
            if (folder / "stats.json").exists():
                continue
            start = time()
            s = TaskSearch(probe, space, y, None, torch.Generator(device).manual_seed(case), 20, gain=task.gain(label))
            s.dump = [] if args.dump else None
            while len(s.z) <= args.budget:
                n = min(20, args.budget + 1 - len(s.z))
                s.run(space.sample(n, s.gen)) if method == "search" else s.scan(n, blind=method == "blindscan")
            runtime, history = time() - start, [{k: v for k, v in h.items() if k not in ("x", "wrong_classes")} for h in s.history]
            best = s.best or {"z": s.z[0], "x": image[0], "logits": y, "lpips": torch.zeros(())}
            folder.mkdir(parents=True, exist_ok=True)
            save_image(image, folder / f"origin_{label}.png")
            if args.dump:
                torch.save({"seed": (image[0] * 255).round().byte().cpu(), "label": label, "value": y[label].item() > 0, "failures": s.dump}, folder / "failures.pt")
            save_image(best["x"], folder / f"taget_{label}.png")
            (folder / "stats.json").write_text(json.dumps({
                "origin": label, "success": s.best is not None, "budget_used": len(s.z) - 1 + trials, "seed_trials": trials, "runtime": runtime,
                "lpips": best["lpips"].item(), "margin": task.gain(label)(best["logits"][None])[0].item(), "z": best["z"].tolist(), "concepts": task.concepts, "curve": history}))
            print(f"case {case} {task.CLASSES[label]} {method}: " + " ".join(f"{h['best_lpips'] or 9:.3f}" for h in history)
                  + f" seeds {trials} {runtime:.0f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=TASKS)
    p.add_argument("--methods", nargs="+", default=["scan", "blindscan", "search"], choices=["scan", "blindscan", "search"])
    p.add_argument("--cases", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--seed_base", type=int, default=2 * 10**6)
    p.add_argument("--level", type=int, default=0, help="CelebA: also mix the features of this many of the deepest down blocks.")
    p.add_argument("--groups", type=int, nargs="+", help="CelebA: steer only these of the blocks selected by --level, numbered in the order of the network. Faces: groups of blocks with a text input.")
    p.add_argument("--bank", type=int, default=1024, help="CelebA: number of generated faces the mixed features are chosen from.")
    p.add_argument("--same", action="store_true", help="CelebA: mix faces with the same predicted value, so that the attribute itself is not mixed in.")
    p.add_argument("--gamma", type=float, default=0, help="CelebA: steer with attribute directions, a share of 1 adds this multiple of the mean difference. Faces: a share of 1 moves this multiple of the way to the other prompt.")
    p.add_argument("--own", action="store_true", help="CelebA: one of the eight directions is that of the tested attribute.")
    p.add_argument("--free", action="store_true", help="CelebA, with --gamma: do not rescale the changed features to the length of the features of the seed.")
    p.add_argument("--fixed", choices=["drop", "clean"], help="CelebA, with --own: leave out the direction of the tested attribute, or also remove its part from the others.")
    p.add_argument("--space", default="class", choices=["class", "blend"],
                   help="CelebA and faces: blend mixes the latent before the first changed step with those of the concepts instead of changing features in all later steps.")
    p.add_argument("--lora", help="Faces: file of the CelebA LoRA of GIFTbench.")
    p.add_argument("--added", action="store_true", help="Faces: every concept keeps the tested attribute, no prompt without it.")
    p.add_argument("--conditions", action="store_true", help="Faces: the concepts can also be conditions such as light and pose.")
    p.add_argument("--budget", type=int, default=100)
    p.add_argument("--phases", type=int, nargs=4, default=[0, 4, 8, 14], help="Denoising steps from which a modulation can start.")
    p.add_argument("--dump", action="store_true", help="Store every failure of the search in failures.pt.")
    p.add_argument("--grid", type=int, default=0, help="Only store image grids: 1 from the second phase on, 2 from the first.")
    p.add_argument("--out", default="defaults/hynea/runs/blackbox_tasks_pilot")
    main(p.parse_args())
