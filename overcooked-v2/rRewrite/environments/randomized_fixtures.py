from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from jaxmarl.environments.overcooked_v2.common import StaticObject
from jaxmarl.environments.overcooked_v2.layouts import Layout
from jaxmarl.environments.overcooked_v2.overcooked import OvercookedV2
from jaxmarl.wrappers.baselines import OvercookedV2LogWrapper


KITCHEN_NAME = "shuffled_fixture_kitchen"
KITCHEN_GRID = """\
WPOWBXW
W  A  W
W     W
W  A  W
WWWPWWW
"""
FIXTURE_CODES = {
    "pots": StaticObject.POT,
    "ingredients": StaticObject.ingredient_pile(0),
    "plates": StaticObject.PLATE_PILE,
    "delivery": StaticObject.GOAL,
}


class RandomizedFixtureOvercooked(OvercookedV2):
    """Shuffle fixtures along two counters bordering a connected open floor."""

    def __init__(self, randomize, **kwargs):
        layout = Layout.from_string(KITCHEN_GRID, possible_recipes=[[0, 0, 0]])
        super().__init__(layout=layout, **kwargs)
        self.randomize = tuple(randomize)
        movable = {StaticObject.WALL, *(FIXTURE_CODES[name] for name in self.randomize)}
        grid = np.asarray(layout.static_objects)

        # Every candidate slot is next to the floor. Corners and fixed fixtures stay put.
        slots = [
            (row, column)
            for row in (0, self.height - 1)
            for column in range(1, self.width - 1)
            if grid[row, column] in movable
        ]
        slot_indices = np.full(grid.shape, -1, dtype=np.int32)
        for index, (row, column) in enumerate(slots):
            slot_indices[row, column] = index
        self.slot_indices = jnp.asarray(slot_indices)
        self.fixture_values = jnp.asarray([grid[row, column] for row, column in slots])

    def sample_fixture_grid(self, key):
        fixtures = jax.random.permutation(key, self.fixture_values)
        # Gather into the slots. Batched scatter corrupted grids on the pinned CUDA runtime.
        return jnp.where(
            self.slot_indices >= 0, fixtures[self.slot_indices], self.layout.static_objects,
        )

    @partial(jax.jit, static_argnums=0)
    def step(self, key, state, actions, reset_state=None):
        if self.randomize and reset_state is None:
            # Automatic episode resets keep this kitchen's current fixture positions.
            _, reset_key = jax.random.split(key)
            _, reset_state = self.reset(reset_key)
            grid = reset_state.grid.at[..., 0].set(state.grid[..., 0])
            reset_state = reset_state.replace(grid=grid)
        return super().step(key, state, actions, reset_state=reset_state)


class FixtureKitchens:
    """Run one vectorized batch, with one fixture arrangement per group of kitchens."""

    def __init__(self, env, layout_groups):
        self.env = env
        self.layout_groups = layout_groups
        self.agents = env.agents
        self.num_agents = env.num_agents
        self.observation_space = env.observation_space
        self.action_space = env.action_space

        logged = OvercookedV2LogWrapper(env, replace_info=False)
        self._reset = jax.vmap(logged.reset)
        self.step = jax.vmap(logged.step)

    def reset(self, keys):
        observations, kitchens = self._reset(keys)
        if not self.env.randomize:
            return observations, kitchens

        # Only the fixture RNG is shared within a group. Each chef spawn uses its own key.
        groups = keys.reshape(self.layout_groups, -1, *keys.shape[1:])
        fixture_keys = jax.vmap(jax.random.fold_in, in_axes=(0, None))(groups[:, 0], 1)
        grids = jax.vmap(self.env.sample_fixture_grid)(fixture_keys)
        grids = jnp.repeat(grids, groups.shape[1], axis=0)

        state = kitchens.env_state
        state = state.replace(grid=state.grid.at[..., 0].set(grids))
        return jax.vmap(self.env.get_obs)(state), kitchens.replace(env_state=state)
