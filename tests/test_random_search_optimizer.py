import numpy as np

from defaults.mmm.optimizer_modules import BudgetAwareSampling
from src.optimizer import RandomSearchOptimizer


def _make(n_var=5, batch=8):
    sampling = BudgetAwareSampling(1.0, "image", n_var, 0)
    return RandomSearchOptimizer(
        bounds=(0, 1),
        num_objectives=2,
        solution_shape=(n_var,),
        batch_size=batch,
        sampler=lambda n, _v: sampling._do(None, n),
    )


def test_batches_are_independent_and_budget_feasible():
    np.random.seed(0)
    opt = _make()
    a = opt.get_x_current().copy()
    opt.assign_fitness([np.random.rand(8), np.random.rand(8)])
    opt.update()
    b = opt.get_x_current()
    assert a.shape == b.shape == (8, 5)
    assert not np.allclose(a, b)
    assert (b >= 0).all() and (b.sum(axis=1) <= 1.0 + 1e-9).all()


def test_archive_is_pareto_front_over_all_batches():
    np.random.seed(1)
    opt = _make(batch=4)
    seen = []
    for _ in range(5):
        f = np.random.rand(2, 4)
        seen.append(f.T)
        opt.assign_fitness([f[0], f[1]])
        opt.update()
    pts = np.vstack(seen)
    front = {tuple(np.round(c.fitness, 12)) for c in opt.best_candidates}
    expected = {
        tuple(np.round(p, 12))
        for p in pts
        if not any((q <= p).all() and (q < p).any() for q in pts)
    }
    assert front == expected


def test_reset_clears_archive():
    np.random.seed(2)
    opt = _make()
    opt.assign_fitness([np.zeros(8), np.zeros(8)])
    opt.reset()
    assert len(opt.best_candidates) == 1
    assert np.isinf(opt.best_candidates[0].fitness).all()
