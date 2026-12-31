"""Repeats final runs only to count the work of the generator, because the start step of every single evaluation was not stored.
Adds "generator_samples" (images passed through the denoising network, summed over all steps, both guidance halves count) to the new stats.json.
The seed is included, the one-time bank of CelebA is not. Run: python count_steps.py imagenet|celeba <arguments of boundary_loop.py or task_loop.py>
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path += [str(HERE.parents[1]), str(HERE), str(HERE.parent)]
COUNT = {"samples": 0, "last": 0}


def counted(module) -> None:
    def hook(m, inputs):
        COUNT["samples"] += len(inputs[0])

    module.register_forward_pre_hook(hook)


def main(kind: str, args: list[str]) -> None:
    write = Path.write_text

    def store(self, text, *a, **k):  # Everything since the previous test case belongs to this one, as every case starts with its seed.
        if self.name == "stats.json":
            text = json.dumps(json.loads(text) | {"generator_samples": COUNT["samples"] - COUNT["last"]})
            COUNT["last"] = COUNT["samples"]
        return write(self, text, *a, **k)

    Path.write_text = store
    script, kind = HERE / ("boundary_loop.py" if kind == "imagenet" else "task_loop.py"), kind
    if kind == "imagenet":
        import steering

        init = steering.Sampler.__init__

        def patched(self, model, *a, **k):
            init(self, model, *a, **k)
            counted(model.blocks[0])

        steering.Sampler.__init__ = patched
    else:
        import src.manipulator.diffusion_manipulator._load_models as models

        load = models.load_ldm_celebhq

        def loaded(device):
            parts = load(device)
            counted(parts[0])
            return parts

        models.load_ldm_celebhq = loaded
    sys.argv = [str(script), *args]
    exec(compile(script.read_text(), str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
