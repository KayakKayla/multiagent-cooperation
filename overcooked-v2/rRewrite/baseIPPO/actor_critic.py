from typing import Dict, Sequence

import distrax
import jax
from jax import numpy as jnp
from flax import linen as nn
from flax.linen.initializers import constant, orthogonal

from .cnn import CNN
from .rnn import ScannedRNN

# this is the actor *and* the critic

class ActorCriticRNN(nn.Module):
    action_dim: int # number of actions possible
    config: Dict # from the config file

    @nn.compact
    def __call__(self, hidden, x): # hidden: hidden state/chefs processed memories
        # obs: observations for each chef for one or more steps
        # dones: flags for each chef for each step whether or not to clear it
        obs, dones = x

        embedding = obs

        if self.config["ACTIVATION"] == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh

        embed_model = CNN(
            output_size=self.config["GRU_HIDDEN_DIM"],
            activation=activation,
        )
        embedding = jax.vmap(embed_model)(embedding) # map to apply cnn to each step

        # normalizes cnn output and applies learned scale + offsets per position
        embedding = nn.LayerNorm()(embedding)

        # Apply GRU RNN. after this, hidden is final memory to pass forward, embedding
        # is sequence of memory vectors per step/chef
        rnn_in = (embedding, dones)
        hidden, embedding = ScannedRNN(
            metal_compat=self.config.get("RUNTIME", {}).get("METAL_COMPATIBILITY", False),
            unroll=self.config.get("GRU_UNROLL", 1),
        )(hidden, rnn_in)

        # FC (fully connected) output layers for the actor (action probabilities)
        actor_mean = nn.Dense(
            self.config["FC_DIM_SIZE"],
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
        )(embedding)
        actor_mean = nn.relu(actor_mean)
        actor_mean = nn.Dense( # small initialization scale so starts roughly even
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_mean)

        # build distribution over the actions from the logits (which are just raw scores)
        pi = distrax.Categorical(logits=actor_mean)

        # FC output layers for the critic (single output dim)
        critic = nn.Dense(
            self.config["FC_DIM_SIZE"],
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
        )(embedding)
        critic = nn.relu(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            critic
        )

        # squeeze just puts critic value directly instead of single-valued array per chef
        return hidden, pi, jnp.squeeze(critic, axis=-1)

# Memoryless alternative (currently unused but present in the overcookedv2 source)
class ActorCritic(nn.Module):
    action_dim: int
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        if self.activation == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh

        embedding = CNN(
            output_size=self.config["GRU_HIDDEN_DIM"],
            activation=activation,
        )(x)

        actor_mean = nn.Dense(
            128, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0)
        )(embedding)
        actor_mean = activation(actor_mean)
        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_mean)
        pi = distrax.Categorical(logits=actor_mean)

        critic = nn.Dense(
            128, kernel_init=orthogonal(jnp.sqrt(2)), bias_init=constant(0.0)
        )(embedding)
        critic = activation(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            critic
        )

        return pi, jnp.squeeze(critic, axis=-1)
