"""Small search spaces for steering the frozen SiT, and the projector from logit contrasts to steering coefficients."""

import torch
from torch import Tensor, nn


class Sampler:
    """The deterministic SiT sampler (same time grid as the seed) with optional changes at noise, class or block outputs."""

    def __init__(self, model: nn.Module, cfg: float = 1.5, steps: int = 50) -> None:
        self.model, self.cfg, self.steps = model, cfg, steps
        self.null = model.y_embedder.num_classes

    @torch.no_grad()
    def __call__(self, noise: Tensor, y_emb: Tensor, hook=None) -> Tensor:
        """hook(block index, tokens of both guidance halves, step) returns the changed tokens."""
        m, n = self.model, noise.size(0)
        y = torch.cat([y_emb, m.y_embedder.embedding_table.weight[self.null].expand(n, -1)])
        grid, x = torch.linspace(1, 0, self.steps + 1, device=noise.device), noise
        for i, (t, t_next) in enumerate(zip(grid[:-1], grid[1:])):
            h = m.x_embedder(torch.cat([x, x])) + m.pos_embed
            c = m.t_embedder(t.expand(2 * n)) + y
            for b, block in enumerate(m.blocks):
                h = block(h, c)
                if hook is not None:
                    h = hook(b, h, i)
            v_cond, v_null = m.unpatchify(m.final_layer(h, c)).chunk(2)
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

        return self.sampler(noise, y_emb, hook)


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
