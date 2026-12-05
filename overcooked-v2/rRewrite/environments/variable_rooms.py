"""Variable-size onion kitchens on a fixed canvas for batched PPO."""

from collections import deque

import jax
import jax.numpy as jnp
import numpy as np

from jaxmarl.environments.overcooked_v2.common import Direction, Position, StaticObject
from jaxmarl.environments.overcooked_v2.layouts import Layout
from jaxmarl.environments.overcooked_v2.overcooked import OvercookedV2
from jaxmarl.wrappers.baselines import OvercookedV2LogWrapper


FIXTURES = (StaticObject.POT, StaticObject.POT, StaticObject.ingredient_pile(0),
            StaticObject.PLATE_PILE, StaticObject.GOAL)
DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def distances(floor, start):
    """Shortest walking distances on a four-neighbor floor, in (row, column)."""
    reached = {start: 0}
    queue = deque([start])
    while queue:
        row, col = queue.popleft()
        for dy, dx in DELTAS:
            neighbor = row + dy, col + dx
            if neighbor in floor and neighbor not in reached:
                reached[neighbor] = reached[row, col] + 1
                queue.append(neighbor)
    return reached


def fixture_locations(floor):
    """Every wall that a chef on this reachable floor can face and use."""
    return {(row + dy, col + dx) for row, col in floor for dy, dx in DELTAS} - floor


def parking_square(floor):
    """A chef can park here while the other still reaches every fixture slot."""
    slots = fixture_locations(floor)
    for tile in sorted(floor):
        free = floor - {tile}
        if not slots.issubset(fixture_locations(free)):
            continue
        reachable = distances(free, min(free))
        if len(reachable) == len(free):
            return tile
    return None


def generate_shape(rng, height, width):
    """Carve corner notches and counter segments, rejecting disconnected kitchens."""
    for _ in range(256):
        floor = {(y, x) for y in range(1, height - 1) for x in range(1, width - 1)}
        for y0, dy in ((1, 1), (height - 2, -1)):
            for x0, dx in ((1, 1), (width - 2, -1)):
                if rng.random() < 0.45:
                    depth, breadth = rng.integers(1, 3, size=2)
                    for y in range(depth):
                        for x in range(breadth):
                            floor.discard((y0 + dy * y, x0 + dx * x))
        for _ in range(rng.integers(0, 4)):
            y, x = rng.integers(1, height - 1), rng.integers(1, width - 1)
            dy, dx = DELTAS[rng.integers(4)]
            for i in range(rng.integers(1, 1 + max(height, width) // 2)):
                floor.discard((y + i * dy, x + i * dx))
        if len(floor) < 6:
            continue
        ys, xs = zip(*floor)
        if (min(ys), max(ys), min(xs), max(xs)) != (1, height - 2, 1, width - 2):
            continue
        if len(distances(floor, min(floor))) == len(floor) and parking_square(floor) is not None:
            return floor
    raise RuntimeError(f"Could not build a playable {height} by {width} room")


class VariableRoom(OvercookedV2):
    def __init__(self, *, min_size=5, max_size=9, shape_count=2048, shape_seed=42, **kwargs):
        if not 5 <= min_size <= max_size or shape_count < 1:
            raise ValueError("Require 5 <= min_size <= max_size and shape_count >= 1")
        if kwargs.get("random_reset") or kwargs.get("observation_type", "default") != "default":
            raise ValueError("This experiment uses empty inventories and grid observations")
        rng = np.random.default_rng(shape_seed)
        floors = np.zeros((shape_count, max_size, max_size), dtype=bool)
        slots = np.zeros_like(floors)
        for i in range(shape_count):
            height, width = rng.integers(min_size, max_size + 1, size=2)
            floor = generate_shape(rng, height, width)
            floors[i][tuple(zip(*floor))] = True
            slots[i][tuple(zip(*fixture_locations(floor)))] = True

        # Only the template's dimensions, agent count and one-onion recipe type
        # are shared. Each live episode carries its own walls in state.grid.
        layout = Layout([(x, y) for y, x in np.argwhere(floors[0])[:2]],
                        np.where(floors[0], StaticObject.EMPTY, StaticObject.WALL),
                        1, [[0, 0, 0]])
        self.shuffle_spawns = kwargs.pop("random_agent_positions", True)
        super().__init__(layout=layout, random_agent_positions=False, **kwargs)
        _, self.empty_state = super().reset(jax.random.PRNGKey(0))
        self.floors = jnp.asarray(floors.reshape(shape_count, -1))
        self.slots = jnp.asarray(slots.reshape(shape_count, -1))

    def reset(self, key):
        shape_key, fixture_key, spawn_key, direction_key = jax.random.split(key, 4)
        index = jax.random.randint(shape_key, (), 0, len(self.floors))
        floor, slots = self.floors[index], self.slots[index]
        # Independent random ranks sample slots and spawns without replacement.
        ranks = jax.random.uniform(fixture_key, slots.shape)
        _, targets = jax.lax.top_k(jnp.where(slots, ranks, -1), len(FIXTURES))
        cells = jnp.arange(floor.size)
        walls = jnp.where(floor, int(StaticObject.EMPTY), int(StaticObject.WALL))
        for target, fixture in zip(targets, FIXTURES):
            walls = jnp.where(cells == target, int(fixture), walls)
        ranks = jax.random.uniform(spawn_key, floor.shape) if self.shuffle_spawns else -cells
        _, starts = jax.lax.top_k(jnp.where(floor, ranks, -floor.size - 1), 2)
        facing = (jax.random.randint(direction_key, (2,), 0, len(Direction))
                  if self.shuffle_spawns else self.empty_state.agents.dir)
        agents = self.empty_state.agents.replace(
            pos=Position(x=starts % self.width, y=starts // self.width), dir=facing)
        grid = self.empty_state.grid.at[..., 0].set(walls.reshape(self.height, self.width))
        state = self.empty_state.replace(grid=grid, agents=agents)
        return self.get_obs(state), state


class _BatchRoom(VariableRoom):
    # The batch handles resets after the wrapper has recorded the terminal rewards.
    step = OvercookedV2.step_env


class RoomBatch:
    def __init__(self, **kwargs):
        self.env = _BatchRoom(**kwargs)
        self.agents = self.env.agents
        self.num_agents = self.env.num_agents
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        logged = OvercookedV2LogWrapper(self.env)
        self.reset = jax.vmap(logged.reset)
        self._advance = jax.vmap(logged.step)

    def step(self, keys, state, actions):
        obs, state, rewards, dones, info = self._advance(keys, state, actions)
        # These fixed-length kitchens start together and end together. Sample
        # new geometry only on that step, preserving episode statistics.
        def restart():
            reset_keys = jax.vmap(jax.random.fold_in, in_axes=(0, None))(keys, 1)
            new_obs, env_state = jax.vmap(self.env.reset)(reset_keys)
            return new_obs, state.replace(env_state=env_state)

        obs, state = jax.lax.cond(dones["__all__"][0], restart, lambda: (obs, state))
        return obs, state, rewards, dones, info
