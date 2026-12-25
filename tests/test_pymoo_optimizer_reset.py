import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2

from defaults.mmm.optimizer_modules import BudgetAwareSampling, BudgetRepair
from src.optimizer import PymooOptimizer


def test_reset_discards_evolved_population():
    np.random.seed(0)
    n_var = 20
    opt = PymooOptimizer(
        bounds=(0, 1),
        algorithm=NSGA2,
        algo_params={
            "pop_size": 50,
            "sampling": BudgetAwareSampling(1.0, "image", n_var, 0),
            "repair": BudgetRepair(1.0, "image", n_var, 0),
        },
        num_objectives=2,
        solution_shape=(n_var,),
        save_history=False,
    )
    fresh = opt.get_x_current()[:, 0].mean()
    for _ in range(20):
        x = opt.get_x_current()
        opt._fitness = [-x[:, 0], x[:, 1]]
        opt.update()
    assert opt.get_x_current()[:, 0].mean() > 5 * fresh

    opt.reset()
    x = opt.get_x_current()
    assert x.shape == (50, n_var)
    assert x[:, 0].mean() < 2 * fresh
    assert opt._pymoo_algo.n_iter == 1
