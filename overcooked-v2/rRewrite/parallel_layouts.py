import jax
import jax.numpy as jnp

from jaxmarl.wrappers.baselines import OvercookedV2LogWrapper


def _join_kitchens(groups):
    return jax.tree.map(lambda *arrays: jnp.concatenate(arrays, axis=0), *groups)


class ParallelLayoutKitchens:
    """Batch equal groups of kitchens, with one permanent layout per group."""

    def __init__(self, environments, kitchens_per_layout):
        self.groups = [
            OvercookedV2LogWrapper(env, replace_info=False) for env in environments
        ]
        self.kitchens_per_layout = kitchens_per_layout
        self.agents = self.groups[0].agents
        self.num_agents = self.groups[0].num_agents

    def observation_space(self):
        return self.groups[0].observation_space()

    def action_space(self, agent):
        return self.groups[0].action_space(agent)

    def reset(self, keys):
        key_groups = jnp.split(keys, len(self.groups))
        observations, states = zip(*[
            jax.vmap(group.reset)(group_keys)
            for group, group_keys in zip(self.groups, key_groups)
        ])
        # Layouts can have different grid sizes, so keep their states separate.
        return _join_kitchens(observations), states

    def step(self, keys, states, actions):
        results = []
        for index, (group, state) in enumerate(zip(self.groups, states)):
            start = index * self.kitchens_per_layout
            stop = start + self.kitchens_per_layout
            group_actions = {agent: action[start:stop] for agent, action in actions.items()}
            obs, state, rewards, dones, info = jax.vmap(group.step)(
                keys[start:stop], state, group_actions,
            )

            # Recipe names can differ by layout. PPO uses the shared fields.
            del info["returned_episode_recipe_returns"]
            results.append((obs, state, rewards, dones, info))

        observations, states, rewards, dones, infos = zip(*results)
        return (
            _join_kitchens(observations), states, _join_kitchens(rewards),
            _join_kitchens(dones), _join_kitchens(infos),
        )
