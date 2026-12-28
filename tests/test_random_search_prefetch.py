import numpy as np

from src.optimizer import RandomSearchOptimizer


def _make():
    return RandomSearchOptimizer(
        bounds=(0, 1), num_objectives=2, solution_shape=(5,), batch_size=8
    )


def test_batch_drawn_ahead_equals_normal_update():
    np.random.seed(0)
    normal = _make()
    normal.update()
    np.random.seed(0)
    ahead = _make()
    current = ahead.get_x_current().copy()
    batch = ahead.draw_ahead()
    assert np.array_equal(ahead.get_x_current(), current)
    ahead.update(batch)
    assert np.array_equal(ahead.get_x_current(), normal.get_x_current())
