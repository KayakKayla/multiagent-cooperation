import jax.numpy as jnp
import numpy as np

from jaxmarl.environments.overcooked_v2.overcooked import OvercookedV2


class FixedIngredientOvercooked(OvercookedV2):
    """Use a fixed number of ingredient slots in default observations."""

    def __init__(self, ingredient_slots, **kwargs):
        self.ingredient_slots = ingredient_slots
        super().__init__(**kwargs)

    def _get_obs_shape(self):
        height, width, channels = super()._get_obs_shape()
        missing = self.ingredient_slots - self.layout.num_ingredients
        return height, width, channels + 5 * missing

    def get_obs_default(self, state):
        obs = super().get_obs_default(state)
        n = self.layout.num_ingredients

        # The encoder has five ingredient groups with other channels between them.
        # Each chef has 7 fixed channels, and contents and recipes each have 2.
        ends = np.cumsum([7 + n, 7 + n, 6, n, 2 + n, 2 + n]).tolist()
        own, other, objects, piles, contents, recipe, extra = jnp.split(obs, ends, axis=-1)

        missing = self.ingredient_slots - n
        padding = ((0, 0), (0, 0), (0, 0), (0, missing))

        def pad(group):
            return jnp.pad(group, padding)

        # Put the zeros inside each group so the channel meanings line up across maps.
        return jnp.concatenate(
            (pad(own), pad(other), objects, pad(piles), pad(contents), pad(recipe), extra),
            axis=-1,
        )
