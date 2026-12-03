from typing import Callable

from jax import numpy as jnp
from jax import Array

from flax import linen as nn
from flax.linen.initializers import orthogonal, constant

# All layers/models subclass nn.Module
# also note all nn.Module subclasses are turned into dataclasses, so declarations in 
# class body are automatically accepted as constructor argument
class CNN(nn.Module):
    # NB: linen treats callable attributes as class methods, unless you include type annotation
    activation: Callable[[Array], Array]# = nn.relu # having a default is fine but makes pylint angry
    output_size: int = 64

    @nn.compact # just means we are defining submodules inline (as opposed to eg. self.conv1 = ... in setup function)
    def __call__(self, x):
        """Transforms input x through convolution layers (one forward pass)
        
        Three 1x1 convolution layers to combine info from all channels on each tile,
        third one reduces features to 8 to make following 3x3 convolutions more efficient
        (per OvercookedV2 paper)
        """

        # currently all use default padding 'SAME': preserves dimensions
        x = nn.Conv(
            features=128,
            kernel_size=(1, 1),
            kernel_init=orthogonal(jnp.sqrt(2)), # initialize with orthogonal vectors, scale by sqrt(2)
            bias_init=constant(0.0)
        )(x)
        x = self.activation(x)

        x = nn.Conv(
            features=128,
            kernel_size=(1, 1),
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0)
        )(x)
        x = self.activation(x)

        # reduce to 8 channels
        x = nn.Conv(
            features=8,
            kernel_size=(1,1),
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0)
        )(x)
        x = self.activation(x)

        # 3x3 layers
        x = nn.Conv(
            features=16,
            kernel_size=(3, 3),
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0)
        )(x)
        x = self.activation(x)

        x = nn.Conv(
            features=32,
            kernel_size=(3, 3),
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0)
        )(x)
        x = self.activation(x)

        x = nn.Conv(
            features=32,
            kernel_size=(3, 3),
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0)
        )(x)
        x = self.activation(x)

        x = x.reshape((x.shape[0], -1)) # flatten into one giant array per agent

        x = nn.Dense(
            features=self.output_size,
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0)
        )(x)
        x = self.activation(x)

        return x
