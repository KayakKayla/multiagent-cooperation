import unittest

import jax
import numpy as np

from rRewrite.environments.randomized_fixtures import (
    FIXTURE_CODES,
    FixtureKitchens,
    RandomizedFixtureOvercooked,
)


class RandomizedFixtureTests(unittest.TestCase):
    def test_full_batch_preserves_fixture_counts(self):
        env = RandomizedFixtureOvercooked(FIXTURE_CODES, agent_view_size=2)
        batch = FixtureKitchens(env, 256)
        keys = jax.random.split(jax.random.PRNGKey(123), 256)
        _, kitchens = jax.jit(batch.reset)(keys)

        grids = np.asarray(kitchens.env_state.grid[..., 0]).reshape(256, -1)
        template = np.asarray(env.layout.static_objects).ravel()
        expected = np.broadcast_to(np.sort(template), grids.shape)
        np.testing.assert_array_equal(np.sort(grids, axis=1), expected)
        self.assertGreater(len(np.unique(grids, axis=0)), 200)


if __name__ == "__main__":
    unittest.main()
