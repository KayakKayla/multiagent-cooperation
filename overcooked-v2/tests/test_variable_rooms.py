import unittest
from collections import deque

import jax
import jax.numpy as jnp
import numpy as np

from jaxmarl.environments.overcooked_v2.common import OvercookedActionsEnum as Act, StaticObject
from jaxmarl.environments.overcooked_v2.settings import DELIVERY_REWARD, POT_COOK_TIME
from rRewrite.environments.variable_rooms import (
    DELTAS, FIXTURES, RoomBatch, VariableRoom, distances, fixture_locations, parking_square,
)


def path(floor, start, targets):
    queue = deque([start])
    previous = {start: None}
    while queue:
        cell = queue.popleft()
        if cell in targets:
            result = [cell]
            while previous[result[-1]] is not None:
                result.append(previous[result[-1]])
            return result[::-1]
        for dy, dx in DELTAS:
            nxt = cell[0] + dy, cell[1] + dx
            if nxt in floor and nxt not in previous:
                previous[nxt] = cell
                queue.append(nxt)
    raise AssertionError("Unreachable target")


def delivery_script(grid, starts):
    """Park the nearer chef, then actually cook, plate, and deliver with the other."""
    floor = set(map(tuple, np.argwhere(grid == StaticObject.EMPTY)))
    park = parking_square(floor)
    routes = [path(floor, start, {park}) for start in starts]
    parked = min(range(2), key=lambda i: len(routes[i]))
    cook = 1 - parked
    axes = dict(zip(DELTAS, (Act.up, Act.down, Act.left, Act.right)))
    actions = []

    def append(agent, action):
        pair = [Act.stay, Act.stay]
        pair[agent] = action
        actions.append(pair)

    def walk(agent, route):
        for a, b in zip(route, route[1:]):
            append(agent, axes[b[0] - a[0], b[1] - a[1]])

    walk(parked, routes[parked])
    floor.remove(park)
    pos = starts[cook]
    pot = tuple(np.argwhere(grid == StaticObject.POT)[0])

    def use(target):
        nonlocal pos
        adjacent = {(target[0] + dy, target[1] + dx) for dy, dx in DELTAS}
        route = path(floor, pos, adjacent)
        walk(cook, route)
        pos = route[-1]
        append(cook, axes[target[0] - pos[0], target[1] - pos[1]])
        append(cook, Act.interact)

    for _ in range(3):
        use(tuple(np.argwhere(grid == StaticObject.ingredient_pile(0))[0]))
        use(pot)
    use(tuple(np.argwhere(grid == StaticObject.PLATE_PILE)[0]))
    actions.extend([[Act.stay, Act.stay]] * POT_COOK_TIME)
    use(pot)
    use(tuple(np.argwhere(grid == StaticObject.GOAL)[0]))
    return actions


class VariableRoomTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.options = dict(min_size=5, max_size=9, shape_count=256, shape_seed=42,
                           agent_view_size=2, random_agent_positions=True)
        cls.env = VariableRoom(**cls.options)

    def test_bank_and_batched_fixture_placement(self):
        env = self.env
        sizes = set()
        for mask, slots in zip(np.asarray(env.floors), np.asarray(env.slots)):
            floor = set(map(tuple, np.argwhere(mask.reshape(9, 9))))
            ys, xs = zip(*floor)
            sizes.add((max(ys) + 2, max(xs) + 2))
            self.assertEqual(len(distances(floor, min(floor))), len(floor))
            self.assertIsNotNone(parking_square(floor))
            self.assertEqual(fixture_locations(floor),
                             set(map(tuple, np.argwhere(slots.reshape(9, 9)))))
        self.assertEqual(len(sizes), 25)
        keys = jax.random.split(jax.random.PRNGKey(77), 256)
        obs, states = jax.jit(jax.vmap(env.reset))(keys)
        self.assertEqual(obs["agent_0"].shape, (256, 5, 5, 30))
        grids = np.asarray(states.grid[..., 0])
        for grid, xs, ys in zip(grids, np.asarray(states.agents.pos.x), np.asarray(states.agents.pos.y)):
            floor = set(map(tuple, np.argwhere(grid == StaticObject.EMPTY)))
            placed = grid[(grid != StaticObject.EMPTY) & (grid != StaticObject.WALL)]
            self.assertEqual(sorted(placed), sorted(FIXTURES))
            self.assertTrue(all(grid[y, x] == StaticObject.EMPTY for y, x in zip(ys, xs)))
            self.assertEqual(len(set(zip(ys, xs))), 2)
            slots = fixture_locations(floor)
            self.assertTrue(all(tuple(cell) in slots for cell in
                                np.argwhere((grid != StaticObject.EMPTY) & (grid != StaticObject.WALL))))
        self.assertGreater(len(np.unique(grids, axis=0)), 250)

    def test_scripted_delivery_in_simulator(self):
        env = self.env
        keys = jax.random.split(jax.random.PRNGKey(7), 32)
        _, states = jax.jit(jax.vmap(env.reset))(keys)
        scripts = []
        for grid, xs, ys in zip(np.asarray(states.grid[..., 0]), np.asarray(states.agents.pos.x),
                                np.asarray(states.agents.pos.y)):
            actions = delivery_script(grid, list(zip(ys, xs)))
            self.assertLess(len(actions), env.max_steps)
            scripts.append(actions)
        length = max(map(len, scripts))
        actions = np.full((length, len(keys), 2), Act.stay, dtype=np.int32)
        for i, script in enumerate(scripts):
            actions[:len(script), i] = script

        def advance(state, pair):
            _, state, reward, _, _ = jax.vmap(env.step_env)(
                keys, state, dict(agent_0=pair[:, 0], agent_1=pair[:, 1]))
            return state, reward["agent_0"]

        _, rewards = jax.jit(lambda st, a: jax.lax.scan(advance, st, a))(states, actions)
        np.testing.assert_array_equal(np.asarray(rewards).sum(axis=0),
                                      np.full(len(keys), DELIVERY_REWARD))

    def test_logged_episode_resets(self):
        batch = RoomBatch(**self.options, max_steps=2)
        keys = jax.random.split(jax.random.PRNGKey(50), 8)
        _, state = batch.reset(keys)
        initial = np.asarray(state.env_state.grid[..., 0])
        stay = {a: jnp.full(8, Act.stay) for a in batch.agents}
        step = jax.jit(batch.step)
        _, state, _, dones, _ = step(keys, state, stay)
        self.assertFalse(np.asarray(dones["__all__"]).any())
        np.testing.assert_array_equal(state.env_state.grid[..., 0], initial)
        obs, state, _, dones, _ = step(keys, state, stay)
        self.assertTrue(np.asarray(dones["__all__"]).all())
        self.assertTrue((np.asarray(state.env_state.step) == 0).all())
        self.assertTrue((np.asarray(state.returned_episode_lengths) == 2).all())
        self.assertTrue(np.any(np.asarray(state.env_state.grid[..., 0]) != initial, axis=(1, 2)).all())
        actual = jax.vmap(batch.env.get_obs)(state.env_state)
        for agent in batch.agents:
            np.testing.assert_array_equal(obs[agent], actual[agent])


if __name__ == "__main__":
    unittest.main()
