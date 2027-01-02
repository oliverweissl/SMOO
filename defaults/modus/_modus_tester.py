import json
import logging
import subprocess
from pathlib import Path
from time import time
from typing import Any, Optional

import torch
from torch import Tensor
from torchvision.utils import save_image

from src import SMOO
from src.manipulator.diffusion_manipulator.modulation import ModulationCandidate, ModulationManipulator
from src.objectives import CriterionCollection
from src.optimizer import ModulationOptimizer

from ._experiment_config import ModusConfig
from ._tasks import TASKS


class ModusTester(SMOO):
    """
    The procedure of MODUS. It is the same for every task, SUT, ablation and pilot, they only differ in their components and settings.

    For every test case: generate a seed that the SUT recognizes, choose the concepts, and search for the failure with the smallest visual change.
    The selection of the modulated blocks runs the same search on pilot seeds.
    """

    SEEDS = {"pilot": 2 * 10**6, "final": 2 * 10**7}
    TOLERANCE = 0.1  # Block selection: sets within this distance of the best failure rate find about as many failures.
    CACHE = Path("defaults/modus/runs/cache")

    _manipulator: ModulationManipulator
    _optimizer: ModulationOptimizer
    _objectives: CriterionCollection
    _config: ModusConfig

    def __init__(self, *, sut: Any, manipulator: ModulationManipulator, optimizer: ModulationOptimizer, objectives: CriterionCollection, config: ModusConfig) -> None:
        """
        Initialize the tester.

        :param sut: The system-under-test.
        :param manipulator: The generator with its concepts.
        :param optimizer: The search.
        :param objectives: The failure margin and the visual change, in this order.
        :param config: The settings.
        """
        super().__init__(sut=sut, manipulator=manipulator, optimizer=optimizer, objectives=objectives, restrict_classes=None, use_wandb=False)
        self._config, self._task = config, TASKS[config.task]
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.CACHE.mkdir(parents=True, exist_ok=True)
        self._manipulator.calibrate(self._sut.process_input, self.CACHE)

    def test(self, cases: list[int], out: Path) -> None:
        """
        Generate test cases.

        :param cases: The numbers of the test cases.
        :param out: The output folder. Finished test cases in it are skipped.
        """
        self._claim(out)
        for case in cases:
            label = self._label(case)
            folder = out / f"custom_class_{label}_{case}"
            if (folder / "stats.json").exists():
                continue
            self._manipulator.generator_samples = 0
            seed = self._find_seed(case)
            if seed is None:
                print(f"case {case}: no valid seed for {self._task.labels[label]}", flush=True)
                continue
            self._save(folder, case, label, seed, *self._search(case, label, *seed[:3]))

    def select_blocks(self, cases: list[int], out: Path) -> dict[str, Any]:
        """
        Select the groups of blocks that receive the mix.

        First, every group alone: all concepts at full share from the first step, without a search. Then the groups are added in the order of their effect,
        with the full search for every set. Among the sets that find about as many failures as the best one, the one with the smallest visual change is selected.

        :param cases: The numbers of the pilot cases.
        :param out: The output folder.
        :returns: The results and the selected set.
        """
        assert self._config.split == "pilot", "Settings are chosen on pilot seeds only."
        names = self._manipulator.GROUPS
        rows = self._probe_groups(cases, out / "groups")
        effect = {g: (len({r["case"] for r in rows if r["group"] == g and r["failure"]}), sum(r["failure"] for r in rows if r["group"] == g)) for g in range(len(names))}
        order = sorted(effect, key=effect.get, reverse=True)
        sets = {}
        for k in range(1, len(names) + 1):
            chosen = tuple(sorted(order[:k]))
            self._use_blocks(None if k == len(names) else chosen)
            folder = out / ("set_" + "_".join(map(str, chosen)))
            self.test(cases, folder)
            sets[" + ".join(names[g] for g in chosen)] = {"blocks": self._config.blocks, **self._summarize(folder)}
        most = max(s["failures"] for s in sets.values())
        close = [n for n, s in sets.items() if s["failures"] >= most - self.TOLERANCE - 1e-9]
        report = {"single groups": {names[g]: effect[g][0] / len(cases) for g in effect}, "sets": sets, "selected": min(close, key=lambda n: sets[n]["lpips"])}
        (out / "selection.json").write_text(json.dumps(report, indent=1))
        return report

    def _label(self, case: int) -> int:
        return list(self._task.labels)[case % len(self._task.labels)]

    def _find_seed(self, case: int, max_trials: int = 100) -> Optional[tuple[ModulationCandidate, Tensor, Tensor, int]]:
        """Draw noise until the SUT sees the label in the image, then choose the concepts."""
        label, gen = self._label(case), torch.Generator(self._device).manual_seed(self.SEEDS[self._config.split] + case)
        self._manipulator.set_label(label)
        for trial in range(1, max_trials + 1):
            candidate, image = self._manipulator.generate_seed(gen)
            valid, y = self._sut.input_valid(image, label)
            if self._task.output == "binary":
                valid = not self._task.required or bool(y[0, label] > 0)
            if valid:
                self._manipulator.choose_concepts(label, y[0])
                return candidate, image, y[0], trial
        return None

    def _search(self, case: int, label: int, candidate: ModulationCandidate, image: Tensor, y: Tensor) -> tuple[list[dict[str, Any]], float]:
        """Find the failure with the smallest visual change for one seed."""
        start = time()
        directions, starts = self._manipulator.prepare(candidate, case)
        gen, history, wrong = torch.Generator(self._device).manual_seed(case), [], set()
        self._optimizer.init_new(self._evaluate(image, y[None], image, y, label)[0], directions, starts, gen, self._config.budget)
        used = 0
        while len(candidates := self._optimizer.get_x_current()):
            candidate.weights = candidates
            images = self._manipulator.get_images(self._manipulator.manipulate([candidate]))
            outputs = self._process(images)
            margin, change = self._evaluate(images, outputs, image, y, label)
            self._optimizer.assign_fitness((margin, change), images, outputs)
            self._optimizer.update()
            used += len(images)
            if self._task.output == "multiclass":
                wrong |= set(outputs[margin > 0].argmax(1).tolist())
            best = self._optimizer.best_candidates
            history.append({"used": used, "hits": int((margin > 0).sum()), "best_lpips": best[0].fitness[1] if best else None, "wrong_classes": sorted(wrong)})
        return history, time() - start

    def _evaluate(self, images: Tensor, outputs: Tensor, seed: Tensor, y: Tensor, label: int) -> tuple[Tensor, Tensor]:
        self._objectives.evaluate_all(images=[seed, images], logits=outputs, initial_predictions=y, label=label, batch_dim=0)
        margin, change = self._objectives.results.values()
        return margin, change

    def _save(self, folder: Path, case: int, label: int, seed: tuple[Any, ...], history: list[dict[str, Any]], runtime: float) -> None:
        """Store the seed, the test case and its statistics. Without a failure, the seed itself is stored as the result."""
        _, image, y, trials = seed
        found = self._optimizer.best_candidates
        result, output = found[0].data if found else (image[0], y)
        target = int(output.argmax()) if self._task.output == "multiclass" else label
        folder.mkdir(parents=True, exist_ok=True)
        save_image(image, folder / f"origin_{label}.png")
        save_image(result, folder / f"taget_{target}.png")
        stats = {
            "origin": label,
            "target": target,
            "success": bool(found),
            "budget_used": history[-1]["used"] + trials,
            "seed_trials": trials,
            "runtime": runtime,
            "margin": found[0].fitness[0] if found else None,
            "lpips": found[0].fitness[1] if found else 0.0,
            "z": found[0].solution.flatten().tolist() if found else [],
            "concepts": self._manipulator.concepts,
            "generator_samples": self._manipulator.generator_samples,
            "curve": history,
        }
        (folder / "stats.json").write_text(json.dumps(stats))
        rounds = " ".join(f"{h['best_lpips'] or 9:.3f}" for h in history)
        print(f"case {case} {self._task.labels[label]}: {rounds} seeds {trials} {runtime:.0f}s", flush=True)

    def _probe_groups(self, cases: list[int], out: Path) -> list[dict[str, Any]]:
        """Modulate every group alone, all concepts at full share from the first step."""
        blocks = self._config.blocks
        self._use_blocks("each alone")
        self._claim(out)
        for case in cases:
            file = out / f"{case}.json"
            if file.exists() or (seed := self._find_seed(case)) is None:
                continue
            (candidate, image, y, _), label, rows = seed, self._label(case), []
            n, starts = self._manipulator.prepare(candidate, case)
            candidate.weights = torch.eye(n, device=self._device)[:, None].expand(-1, starts, -1)
            for g in range(len(self._manipulator.GROUPS)):
                self._manipulator.blocks = (g,)
                images = self._manipulator.get_images(self._manipulator.manipulate([candidate]))
                margin, change = self._evaluate(images, self._process(images), image, y, label)
                rows += [{"case": case, "group": g, "failure": m > 0, "lpips": d} for m, d in zip(margin.tolist(), change.tolist())]
            file.write_text(json.dumps(rows))
        self._use_blocks(blocks)
        return [r for case in cases if (out / f"{case}.json").exists() for r in json.loads((out / f"{case}.json").read_text())]

    def _use_blocks(self, blocks: Any) -> None:
        self._config.blocks = self._manipulator.blocks = blocks
        self._config.changed.pop("blocks", None)
        if blocks != self._task.blocks:
            self._config.changed["blocks"] = blocks

    def _claim(self, out: Path) -> None:
        """Store the settings with the results. A folder with other settings is refused, so results of different settings cannot be mixed."""
        out.mkdir(parents=True, exist_ok=True)
        file, settings = out / "config.json", json.loads(json.dumps(self._config.to_dict()))
        if file.exists():
            old = json.loads(file.read_text())
            different = [k for k in settings if old.get(k) != settings[k]]
            assert not different, f"{out} contains results with other settings: {different}."
            return
        git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
        code = {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no", "--", "src", "defaults", "experiments"))}
        file.write_text(json.dumps(settings | code, indent=1))
        logging.info(f"Settings of {out}: {settings}")

    @staticmethod
    def _summarize(folder: Path) -> dict[str, float]:
        stats = [json.loads(f.read_text()) for f in folder.glob("*/stats.json")]
        found = [s["lpips"] for s in stats if s["success"]]
        return {"cases": len(stats), "failures": len(found) / max(len(stats), 1), "lpips": sum(found) / max(len(found), 1)}
