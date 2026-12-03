import jax
from jax import numpy as jnp
from flax import linen as nn

class ScannedRNN(nn.Module):
    metal_compat: bool = False # for experimental metal compatibility for mac
    unroll: int = 1

    # scan applies the function repeatedly, passing new_rnn_state forward as carry and preserving
    # output at each step in an array. the number of times is decided by the size of axis 0.
    # Basically, the caller can call with an input like [step0 input, step1 input, step2 input] and it will run for all three.
    # If just playing normally, it's just called with [step input]
    def __call__(self, carry, x):
        return nn.scan(
            type(self)._step,
            variable_broadcast="params",
            in_axes=0,
            out_axes=0,
            split_rngs={"params": False},
            unroll=self.unroll,
        )(self, carry, x)

    @nn.compact
    def _step(self, carry, x):
        """Applies the module."""

        rnn_state = carry # previous state
        ins, resets = x # ins is the inputs from the cnn. resets is potential reset flags

        # basically most of the code below is just handling potential memory resets (which are per-chef)
        new_carry = self.initialize_carry(ins.shape[0], ins.shape[1])

        if self.metal_compat:
            # Autodiff also saves scan outputs: keep its reset mask numeric.
            reset = resets[:, jnp.newaxis].astype(rnn_state.dtype)
            rnn_state = (1 - reset) * rnn_state + reset * new_carry
        else:
            rnn_state = jnp.where(
                resets[:, jnp.newaxis],
                new_carry,
                rnn_state,
            )

        # actually does the GRU step. new_rnn_state and y are the same thing, just one is passed forward
        # and one is used to record output at this step
        new_rnn_state, y = nn.GRUCell(features=ins.shape[1])(rnn_state, ins)
        return new_rnn_state, y

    # helper method to make a new memory for when resetting
    @staticmethod
    def initialize_carry(batch_size, hidden_size):
        # Use a dummy key since the default state init fn is just zeros.
        cell = nn.GRUCell(features=hidden_size)
        return cell.initialize_carry(jax.random.PRNGKey(0), (batch_size, hidden_size))
