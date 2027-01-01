"""Small search spaces for steering the frozen SiT, and the projector from logit contrasts to steering coefficients."""

import torch
from torch import Tensor, nn


def to_8bit(x: Tensor) -> Tensor:
    """The image as a PNG stores it (rounding of torchvision's save_image), so the SUT sees exactly the image that is saved and evaluated."""
    return (x.clamp(0, 1) * 255 + 0.5).floor() / 255


class Sampler:
    """The deterministic SiT sampler (same time grid as the seed) with optional changes at noise, class or block outputs."""

    def __init__(self, model: nn.Module, cfg: float = 1.5, steps: int = 50) -> None:
        self.model, self.cfg, self.steps = model, cfg, steps
        self.null = model.y_embedder.num_classes
        self.blocks, self.base = None, None  # Only these blocks get y_emb, all others the class embedding base of the seed. None: every block and the last layer.

    @torch.no_grad()
    def __call__(self, noise: Tensor, y_emb: Tensor, hook=None, start: int = 0, states: list | None = None, stop: int | None = None) -> Tensor:
        """hook(block index, tokens of both guidance halves, step) returns the changed tokens. y_emb may be a function of the step.

        With start > 0, noise is the latent before that step and only the remaining steps are computed, up to (not including) stop.
        A list passed as states receives the latent before every step.
        """
        m, n = self.model, noise.size(0)
        null = m.y_embedder.embedding_table.weight[self.null].expand(n, -1)
        grid, x = torch.linspace(1, 0, self.steps + 1, device=noise.device), noise
        for i, (t, t_next) in enumerate(zip(grid[:-1], grid[1:])):
            if i < start or i >= (stop or self.steps):
                continue
            if states is not None:
                states.append(x)
            h = m.x_embedder(torch.cat([x, x])) + m.pos_embed
            c = m.t_embedder(t.expand(2 * n)) + torch.cat([y_emb(i) if callable(y_emb) else y_emb, null])
            kept = c if self.blocks is None else m.t_embedder(t.expand(2 * n)) + torch.cat([self.base.expand(n, -1), null])
            for b, block in enumerate(m.blocks):
                h = block(h, c if self.blocks is None or b in self.blocks else kept)
                if hook is not None:
                    h = hook(b, h, i)
            v_cond, v_null = m.unpatchify(m.final_layer(h, kept)).chunk(2)
            x = x + (t_next - t) * (v_null + self.cfg * (v_cond - v_null))
        return x


def pca(x: Tensor, k: int) -> Tensor:
    """First k principal directions of x (N, D), each scaled by its standard deviation."""
    x = x - x.mean(0)
    _, s, v = torch.linalg.svd(x, full_matrices=False)
    return v[:k] * (s[:k, None] / max(x.size(0) - 1, 1) ** 0.5)


@torch.no_grad()
def collect(sampler: Sampler, noise: Tensor, y_emb: Tensor, depth: int, k: int, batch: int = 16) -> tuple[Tensor, list[Tensor]]:
    """Directions of the block outputs from generated images only, no SUT queries: whole map at depth, tokens per block."""
    maps, tokens = [], [[] for _ in range(depth)]
    for s in range(0, len(noise), batch):
        n, mean = len(noise[s : s + batch]), 0.0

        def hook(b, h, i):
            nonlocal mean
            if b == depth - 1:
                mean = mean + h[:n] / sampler.steps
            if b < depth and i % 10 == 5:
                tokens[b].append(h[:n, ::16].flatten(0, 1).float().cpu())
            return h

        sampler(noise[s : s + batch], y_emb[s : s + batch], hook)
        maps.append(mean.float().cpu())
    maps = torch.cat(maps)
    return pca(maps.flatten(1), k).view(-1, *maps.shape[1:]), [pca(torch.cat(t), k) for t in tokens]


class Space:
    """Maps coefficients z (N, k) to generated latents. z = 0 gives the seed."""

    def __init__(self, name: str, sampler: Sampler, k: int, depth: int, shift: Tensor, token_dirs: list[Tensor], seed: int = 0) -> None:
        self.name, self.sampler, self.k, self.depth = name, sampler, k, depth
        self.start = 0  # First changed step. The caller then passes the seed's latent before that step instead of the noise.
        p = next(sampler.model.parameters())
        g = torch.Generator().manual_seed(seed)
        table = sampler.model.y_embedder.embedding_table.weight[: sampler.null].float().cpu()
        if name == "noise":
            size = sampler.model.in_channels * sampler.model.x_embedder.num_patches * sampler.model.patch_size**2
            self.basis = torch.linalg.qr(torch.randn(size, k, generator=g))[0].T * size**0.5
        elif name == "class":
            self.basis = pca(table, k)
        elif name == "shift":
            self.basis = shift[:k]
        elif name == "lora":  # Rank k / depth per block, both factors fixed in the token PCA space, z is the core.
            rank = k // depth
            assert rank * depth == k
            down, up = [], []
            for dirs in token_dirs:
                unit = dirs / dirs.norm(dim=1, keepdim=True)
                down.append(torch.randn(rank, len(dirs), generator=g) @ (unit / dirs.norm(dim=1, keepdim=True)) / len(dirs) ** 0.5)
                up.append(torch.randn(rank, len(dirs), generator=g) @ dirs / len(dirs) ** 0.5)
            self.down, self.up = (torch.stack(f).to(p) for f in (down, up))
        else:
            raise ValueError(name)
        if name != "lora":
            self.basis = self.basis.to(p)

    def __call__(self, z: Tensor, noise: Tensor, y_emb: Tensor) -> Tensor:
        n = len(z)
        noise, y_emb, hook = noise.expand(n, -1, -1, -1), y_emb.expand(n, -1), None
        if self.name == "noise":
            moved = noise + (z @ self.basis).view_as(noise)
            noise = moved * noise.flatten(1).norm(dim=1).view(-1, 1, 1, 1) / moved.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
        elif self.name == "class":
            y_emb = y_emb + z @ self.basis
        elif self.name == "shift":
            delta = torch.einsum("nk,ktd->ntd", z, self.basis).repeat(2, 1, 1)
            hook = lambda b, h, i: h + delta if b == self.depth - 1 else h
        else:
            core = z.view(n, self.depth, -1).repeat(2, 1, 1)

            def hook(b, h, i):
                return h + ((h @ self.down[b].T) * core[:, b, None]) @ self.up[b] if b < self.depth else h

        return self.sampler(noise, y_emb, hook, self.start)


class TimedMix:
    """z holds one weight per class and phase of the denoising: how far the class embedding moves towards that class, and when.

    Steps before the first phase stay as in the seed, so its layout is kept. z = 0 gives the seed.
    """

    def __init__(self, sampler: Sampler, y_emb: Tensor, others: Tensor, phases: tuple[int, ...] = (15, 25, 37), scales: tuple[float, ...] = (1, 2, 4),
                 shift: Tensor | None = None, depth: int = 8) -> None:
        """With shift (S, tokens, D), S further entries of z move the output of block depth along these directions."""
        self.sampler, self.y_emb, self.start, self.phases = sampler, y_emb, phases[0], phases
        self.basis = others - y_emb
        # Later phases have less effect, so their weights are scaled up to make all entries of z comparable.
        self.scales = torch.tensor(scales, dtype=y_emb.dtype, device=y_emb.device)[: len(phases)]
        self.mix, self.depth, self.shift = len(others) * len(phases), depth, None if shift is None else shift.to(y_emb)
        self.k = self.mix + (0 if shift is None else len(shift))

    def __call__(self, z: Tensor, latent: Tensor) -> Tensor:
        n = len(z)
        weights = z[:, : self.mix].reshape(n, len(self.phases), -1).to(self.basis)
        moved = self.y_emb + torch.einsum("npc,p,cd->npd", weights, self.scales, self.basis)
        phase, hook = (lambda i: sum(i >= p for p in self.phases) - 1), None
        if self.shift is not None:
            delta = torch.einsum("nk,ktd->ntd", z[:, self.mix :].to(self.shift), self.shift).repeat(2, 1, 1)
            hook = lambda b, h, i: h + delta if b == self.depth - 1 else h
        return self.sampler(latent.expand(n, -1, -1, -1), lambda i: moved[:, phase(i)], hook, self.start)


class ConvexMix:
    """z holds one weight per phase and class: the share of that class in the class embedding during these denoising steps.

    Weights are at least 0 and sum to at most 1 per phase, the original class gets the rest. Anything beyond is a class input the
    generator never saw in training and gives broken textures. z = 0 is the seed, and steps before the first change are taken from it.
    """

    def __init__(self, sampler: Sampler, y_emb: Tensor, others: Tensor, phases: tuple[int, ...] = (0, 4, 8, 14)) -> None:
        self.sampler, self.y_emb, self.basis, self.phases = sampler, y_emb, others - y_emb, phases
        self.k = len(others) * len(phases)

    def project(self, z: Tensor) -> Tensor:
        w = z.view(len(z), len(self.phases), -1).clamp_min(0)
        return (w / w.sum(-1, keepdim=True).clamp_min(1)).flatten(1)

    def sample(self, n: int, gen: torch.Generator) -> Tensor:
        """Random mixes: a random total share per phase, spread over random classes, starting at a random phase."""
        p, c, device = len(self.phases), len(self.basis), self.basis.device
        share = torch.rand(n, p, 1, generator=gen, device=device)
        spread = torch.rand(n, p, c, generator=gen, device=device).clamp_min(1e-6).log().mul(-1) ** 3  # Mostly one or two classes.
        late = torch.arange(p, device=device) >= torch.randint(p, (n, 1), generator=gen, device=device)
        return (share * spread / spread.sum(-1, keepdim=True) * late[..., None]).flatten(1)

    def warm(self, n: int) -> Tensor:
        """Only the first class (the target), from every phase on, with n / phases shares up to 1."""
        p, z = len(self.phases), torch.zeros(n, len(self.phases), len(self.basis), device=self.basis.device)
        for i in range(n):
            z[i, i % p :, 0] = (i // p + 1) / -(-n // p)
        return z.flatten(1)

    def __call__(self, z: Tensor, states: list[Tensor], batch: int = 20) -> Tensor:
        """states: the seed's latents before every step. Images with the same first change are computed together."""
        w = z.view(len(z), len(self.phases), -1).to(self.basis)
        assert w.min() >= 0 and w.sum(-1).max() <= 1.001, "Not a mix of classes, call project first."
        used = (w.sum(-1) > 0).float()
        first = torch.where(used.any(1), used.argmax(1), len(self.phases) - 1)
        moved, out = self.y_emb + torch.einsum("npc,cd->npd", w, self.basis), None
        for f in first.unique().tolist():
            for idx in (first == f).nonzero()[:, 0].split(batch):
                m = moved[idx]
                x = self.sampler(states[self.phases[f]].expand(len(idx), -1, -1, -1), lambda i: m[:, sum(i >= p for p in self.phases) - 1],
                                 start=self.phases[f])
                out = x.new_zeros(len(z), *x.shape[1:]) if out is None else out
                out[idx] = x
        return out


class NoiseMix(ConvexMix):
    """Ablation: the same search on the starting noise. Each concept is another random noise, mixed in on the sphere, so every mix is valid noise.

    There are as many directions as ConvexMix has paths (classes times phases). The class input stays that of the seed.
    """

    def __init__(self, sampler: Sampler, y_emb: Tensor, others: Tensor) -> None:
        self.sampler, self.y_emb, self.basis, self.phases = sampler, y_emb, others, (0,)
        self.k = len(others)

    def __call__(self, z: Tensor, states: list[Tensor], batch: int = 20) -> Tensor:
        out = []
        for w in z.split(batch):
            w = w.to(states[0])
            x = (1 - w.sum(1))[:, None, None, None] * states[0] + torch.einsum("nc,cdhw->ndhw", w, self.basis.to(states[0]))
            size = states[0].norm() * (1 - w.sum(1)) + w @ self.basis.to(states[0]).flatten(1).norm(dim=1)
            x = x * (size / x.flatten(1).norm(dim=1))[:, None, None, None]
            out.append(self.sampler(x, self.y_emb.expand(len(w), -1)))
        return torch.cat(out)


class LatentMix(ConvexMix):
    """Ablation: the same search on the latents between the denoising steps. The class input stays that of the seed.

    The latent before the first changed step is replaced once by a mix, all later steps run as usual.
    blend: mix with the latent that another class reaches at this step from the same noise. The noise part is shared, so the mix is a valid latent.
           It has no effect at step 0, where all latents are the same noise.
    renoise: keep the image part of the latent and mix its noise part with another random noise, on the sphere. At step 0 this is NoiseMix.
    """

    def __init__(self, sampler: Sampler, y_emb: Tensor, states: list[Tensor], others: Tensor, phases: tuple[int, ...], kind: str) -> None:
        """others: class embeddings (blend) or random noises (renoise)."""
        self.sampler, self.y_emb, self.basis, self.phases, self.k = sampler, y_emb, others, phases, len(others) * len(phases)
        grid, self.parts = torch.linspace(1, 0, sampler.steps + 1).tolist(), []
        if kind == "blend":
            reached: list[Tensor] = []
            sampler(states[0].expand(len(others), -1, -1, -1), others, states=reached, stop=max(phases) + 1)
        for p in phases:  # (what stays, seed part of the mix, other parts of the mix, keep the length?)
            if kind == "blend":
                self.parts.append((torch.zeros_like(states[p]), states[p], reached[p], False))
            else:  # x_t = (1 - t) image + t noise, and the step taken from here gives noise - image.
                t, v = grid[p], (states[p + 1] - states[p]) / (grid[p + 1] - grid[p])
                self.parts.append(((1 - t) * (states[p] - t * v), t * (states[p] + (1 - t) * v), t * others.to(states[p]), True))

    def __call__(self, z: Tensor, states: list[Tensor], batch: int = 20) -> Tensor:
        w = z.view(len(z), len(self.phases), -1).to(states[0])
        used, out = (w.sum(-1) > 0).float(), None
        first = torch.where(used.any(1), used.argmax(1), len(self.phases) - 1)
        for f in first.unique().tolist():
            stays, own, other, sphere = self.parts[f]
            for idx in (first == f).nonzero()[:, 0].split(batch):
                share = w[idx, f]
                x = (1 - share.sum(1))[:, None, None, None] * own + torch.einsum("nc,cdhw->ndhw", share, other)
                if sphere:
                    size = own.norm() * (1 - share.sum(1)) + share @ other.flatten(1).norm(dim=1)
                    x = x * (size / x.flatten(1).norm(dim=1))[:, None, None, None]
                x = self.sampler(stays + x, self.y_emb.expand(len(idx), -1), start=self.phases[f])
                out = x.new_zeros(len(z), *x.shape[1:]) if out is None else out
                out[idx] = x
        return out


@torch.no_grad()
def class_evidence(model: nn.Module, latents: Tensor, origin: int, other: int | Tensor, times: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9), noises: int = 2) -> Tensor:
    """How much better the generator denoises clean latents under the original class than under the other one, per image.

    other may be one class per image. Positive: the generator still sees the original class. Uses no classifier and no SUT. The noise is the same for all images.
    """
    g, table = torch.Generator(latents.device).manual_seed(0), model.y_embedder.embedding_table.weight
    n, x0, total = len(latents), latents.float(), 0.0
    pair = table[torch.cat([torch.full((n,), origin, device=latents.device), torch.as_tensor(other, device=latents.device).expand(n)])]
    for _ in range(noises):
        eps = torch.randn(1, *latents.shape[1:], generator=g, device=latents.device)
        for t in times:
            xt = (1 - t) * x0 + t * eps
            c = model.t_embedder(torch.full((2 * n,), t, device=latents.device)) + pair
            h = model.x_embedder(torch.cat([xt, xt])) + model.pos_embed
            for block in model.blocks:
                h = block(h, c)
            v = model.unpatchify(model.final_layer(h, c)).float()
            error = ((v - (eps - x0).repeat(2, 1, 1, 1)) ** 2).flatten(1).mean(1).view(2, n)
            total = total + (error[1] - error[0]) / (error[1] + error[0])
    return total / (noises * len(times))


class Projector:
    """Ridge regression from logit changes to the coefficients that caused them, so a contrast gives a proposal."""

    def __init__(self, z: Tensor, delta: Tensor, ridge: float = 0.1) -> None:
        self.scale, self.center, self.z_mean = delta.std(0) + 1e-6, delta.mean(0), z.mean(0)
        s = (delta - self.center) / self.scale
        gram = s.T @ s + ridge * len(s) * torch.eye(s.size(1), dtype=s.dtype, device=s.device)
        self.weight = torch.linalg.solve(gram, s.T @ (z - self.z_mean))

    def __call__(self, contrast: Tensor) -> Tensor:
        return (contrast / self.scale) @ self.weight


def contrast(logits: Tensor, classes: Tensor, origin: int, target: int, margin: float = 0.5) -> Tensor:
    """Desired minus current logits: origin and target meet halfway and pass by margin, the other classes stay."""
    half = (logits[origin] - logits[target] + margin) / 2
    return half * ((classes == target).to(logits) - (classes == origin).to(logits))


def predictability(z: Tensor, y: Tensor, ridge: float = 0.1, folds: int = 5) -> float:
    """Cross-validated R^2 of a linear model from coefficients to y."""
    z, pred = z / (z.std(0) + 1e-6), torch.empty_like(y)
    for f in range(folds):
        test = torch.arange(len(y), device=y.device) % folds == f
        a, b, mean = z[~test], y[~test], y[~test].mean()
        w = torch.linalg.solve(a.T @ a + ridge * len(a) * torch.eye(a.size(1), device=a.device, dtype=a.dtype), a.T @ (b - mean))
        pred[test] = z[test] @ w + mean
    return 1 - ((y - pred) ** 2).sum().item() / ((y - y.mean()) ** 2).sum().item()
