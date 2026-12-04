import jax
import optax
import wandb
from typing import NamedTuple

from jax import numpy as jnp
from flax.training.train_state import TrainState

import jaxmarl
from jaxmarl.wrappers.baselines import OvercookedV2LogWrapper

from .rnn import ScannedRNN
from .actor_critic import ActorCriticRNN


def batchify(x: dict, agent_list, num_actors):
    x = jnp.stack([x[a] for a in agent_list])
    return x.reshape((num_actors, -1))


def unbatchify(x: jnp.ndarray, agent_list, num_envs, num_actors):
    x = x.reshape((num_actors, num_envs, -1))
    return {a: x[i] for i, a in enumerate(agent_list)}


class Transition(NamedTuple):
    global_done: jnp.ndarray
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    info: jnp.ndarray


def make_trainer(config, *, custom_env=None):
    metal_compat = config.get("RUNTIME", {}).get("METAL_COMPATIBILITY", False)
    if custom_env is None:
        env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
        env = OvercookedV2LogWrapper(env, replace_info=False)
        reset_envs = jax.vmap(env.reset)
        step_envs = jax.vmap(env.step)
    else:
        env = custom_env
        reset_envs, step_envs = env.reset, env.step

    # derived config values
    config["NUM_ACTORS"] = env.num_agents * config["NUM_ENVS"]
    config["NUM_UPDATES"] = (
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )

    # size of subset of chef records across recorded sequence (rollout) used for training
    config["MINIBATCH_SIZE"] = (
        config["NUM_ACTORS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    )

    # linear warmup then cosine decay of learning rate
    def create_learning_rate_fn():
        base_learning_rate = config["LR"]

        # warmup: lr goes from 0 to normal lr at start, so that early rounds which
        # are more affected by randomness have smaller impacts
        lr_warmup = config["LR_WARMUP"]
        update_steps = config["NUM_UPDATES"]
        warmup_steps = int(lr_warmup * update_steps)

        steps_per_epoch = config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"]

        warmup_fn = optax.linear_schedule(
            init_value=0.0,
            end_value=base_learning_rate,
            transition_steps=warmup_steps * steps_per_epoch,
        )
        cosine_epochs = max(update_steps - warmup_steps, 1)

        print("Update steps: ", update_steps)
        print("Warmup epochs: ", warmup_steps)
        print("Cosine epochs: ", cosine_epochs)

        cosine_fn = optax.cosine_decay_schedule(
            init_value=base_learning_rate, decay_steps=cosine_epochs * steps_per_epoch
        )
        schedule_fn = optax.join_schedules(
            schedules=[warmup_fn, cosine_fn],
            boundaries=[warmup_steps * steps_per_epoch],
        )
        return schedule_fn

    # linear decrease function for intermediate training rewards
    rew_shaping_anneal = optax.linear_schedule(
        init_value=1.0, end_value=0.0, transition_steps=config["REW_SHAPING_HORIZON"]
    )

    # the main network (self documenting code is a lie)
    network = ActorCriticRNN(env.action_space(env.agents[0]).n, config=config)

    def init_runner_state(rng):
        # rng is the seed
        rng, _rng = jax.random.split(rng)
        
        # Note that having num_envs here is kind of arbitrary, since the NN processes one
        # env at a time, and right now it just needs to process one to find out what shape
        # of params it will have
        init_x = (
            jnp.zeros((1, config["NUM_ENVS"], *env.observation_space().shape)), # observations
            jnp.zeros((1, config["NUM_ENVS"])), # reset flags
        )
        init_hstate = ScannedRNN.initialize_carry( # dummy memory (shape is not how it is normally)
            config["NUM_ENVS"], config["GRU_HIDDEN_DIM"]
        )

        # initializes the network with the dummy inputs to find shape of/make initial params
        network_params = network.init(_rng, init_hstate, init_x)

        # make transform function/rule: determines how params change
        # note: adam is optimizer function that uses current gradient + running average of past to make changes
        if config["ANNEAL_LR"]:
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(create_learning_rate_fn(), eps=1e-5),
            )
        else:
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(config["LR"], eps=1e-5),
            )

        # holds current state of training 
        train_state = TrainState.create(
            apply_fn=network.apply,
            params=network_params,
            tx=tx,
        )

        # INIT ENV
        rng, _rng = jax.random.split(rng) # create new random key per env so they don't all reset the same
        reset_rng = jax.random.split(_rng, config["NUM_ENVS"])

        # observations and env state for all environments
        obsv, env_state = reset_envs(reset_rng)
        init_hstate = ScannedRNN.initialize_carry( # actual initial memory
            config["NUM_ACTORS"], config["GRU_HIDDEN_DIM"]
        )

        rng, _rng = jax.random.split(rng)
        runner_state = (
            train_state,  # initial weights/optimizer state
            env_state,    # all kitchen states
            obsv,         # initial observations for each chef in all kitchens
            jnp.zeros((config["NUM_ACTORS"]), dtype=bool), # done flags (all false initially)
            jnp.int32(0), # current update step (# of PPO updates)
            init_hstate,  # memory
            _rng,
        )
        return runner_state

    # TRAIN LOOP
    def _update_step(runner_state, _unused):
        """Run one whole PPO update
        
        Note: _unused is because jax.lax.scan normally expects there to be second arg
        that is current inputs. But we get inputs from the simulator state, and just pass
        in None
        """

        # COLLECT TRAJECTORIES
        def _env_step(runner_state, _unused):
            """Advance every kitchen once"""
            (
                train_state,
                env_state,
                last_obs, # most recently collected observations, to act on now
                last_done, # flags to optionally clear GRU memory before processing
                update_step,
                hstate,
                rng,
            ) = runner_state

            # SELECT ACTION
            rng, _rng = jax.random.split(rng)

            # change shape so it's kind of just array of all observations
            # (previously it was like {"agent_0": [agent_0 obs for each kitchen]}, 
            # now it's like [agent_0 obs in all kitchens, ..., agent_1 obs in all kitchen])
            obs_batch = jnp.stack([last_obs[a] for a in env.agents]).reshape(
                -1, *env.observation_space().shape
            )
            ac_in = ( # actor-critic input (adds extra dimension for time step)
                obs_batch[jnp.newaxis, :],
                last_done[jnp.newaxis, :],
            )

            # hstate is new memory, pi is action probabilities, value is critic value
            hstate, pi, value = network.apply(train_state.params, hstate, ac_in)
            action = pi.sample(seed=_rng)  # pick action per chef
            log_prob = pi.log_prob(action) # record likelihood that the action was chosen
            
            # puts actions back into {"agent_0": [action for agent 0 in each env], ...} format
            env_act = unbatchify(
                action, env.agents, config["NUM_ENVS"], env.num_agents
            )
            env_act = {k: v.flatten() for k, v in env_act.items()}

            # STEP ENV
            rng, _rng = jax.random.split(rng)
            rng_step = jax.random.split(_rng, config["NUM_ENVS"]) # random key per env

            # step each env, collect next observations & state, reward from the actions, etc.
            obsv, env_state, reward, done, info = step_envs(rng_step, env_state, env_act)
            original_reward = jnp.array([reward[a] for a in env.agents])

            # this is the number of kitchen steps completed *prior* to this current update
            current_timestep = (
                update_step * config["NUM_STEPS"] * config["NUM_ENVS"]
            )
            anneal_factor = rew_shaping_anneal(current_timestep) # stays constant through update
            reward = jax.tree.map( # total reward including shaped training rewards
                lambda x, y: x + y * anneal_factor, reward, info["shaped_reward"]
            )

            shaped_reward = jnp.array(
                [info["shaped_reward"][a] for a in env.agents]
            )
            combined_reward = jnp.array([reward[a] for a in env.agents])

            # basically just for logging I think
            info["shaped_reward"] = shaped_reward
            info["original_reward"] = original_reward
            info["anneal_factor"] = jnp.full_like(shaped_reward, anneal_factor)
            info["combined_reward"] = combined_reward
            info = jax.tree.map(lambda x: x.reshape((config["NUM_ACTORS"])), info)

            done_batch = batchify(done, env.agents, config["NUM_ACTORS"]).squeeze()

            # stores observation and actions taken at this step
            transition = Transition(
                jnp.tile(done["__all__"], env.num_agents),
                last_done,
                action.squeeze(),
                value.squeeze(),
                batchify(reward, env.agents, config["NUM_ACTORS"]).squeeze(),
                log_prob.squeeze(),
                obs_batch,
                info,
            )

            # next observations/updated state
            runner_state = (
                train_state,
                env_state,
                obsv,
                done_batch,
                update_step,
                hstate,
                rng,
            )

            if metal_compat:
                # jax-metal 0.1.1 loses boolean scan outputs; widen before storage.
                transition = jax.tree.map(
                    lambda x: x.astype(jnp.int32) if x.dtype == jnp.bool_ else x,
                    transition,
                )
            return runner_state, transition

        # Step each env NUM_STEPS times
        initial_hstate = runner_state[-2] # record initial memory, may be needed for replay later
        runner_state, traj_batch = jax.lax.scan(
            _env_step, runner_state, None, config["NUM_STEPS"]
        ) # records final runner state and all Transitions as traj_batch

        # CALCULATE ADVANTAGE
        # advantage is estimate for how much better/worse things are after chosen action, compared to
        # pre-action critic value (by comparing with post-action critic value)
        train_state, env_state, last_obs, last_done, update_step, hstate, rng = (
            runner_state
        )
        last_obs_batch = jnp.stack([last_obs[a] for a in env.agents]).reshape(
            -1, *env.observation_space().shape
        )

        # do one more step so that the last step has a critic value after it's actions to compare with
        ac_in = (
            last_obs_batch[jnp.newaxis, :],
            last_done[jnp.newaxis, :],
        )
        _, _, last_val = network.apply(train_state.params, hstate, ac_in)
        last_val = last_val.squeeze()

        def _calculate_gae(traj_batch, last_val): # gae: generalized advantage estimation
            def _get_advantages(gae_and_next_value, transition):
                # gae and next_value are for the next step, because this is scanned backwards over the
                # steps. (gae here is next advantage)
                gae, next_value = gae_and_next_value
                done, value, reward = (
                    transition.global_done,
                    transition.value,
                    transition.reward,
                )
                delta = (
                    reward # reward earned on this step
                    + config["GAMMA"] * next_value * (1 - done) # estimation of remaining reward
                    - value # estimation of future reward from before this step's action
                )
                
                # GAE_LAMBDA controls how much of evidence from this step is carried back
                gae = (
                    delta
                    + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - done) * gae
                )
                return (gae, value), gae

            _, advantages = jax.lax.scan(
                _get_advantages,
                (jnp.zeros_like(last_val), last_val),
                traj_batch,
                reverse=True,
                unroll=16, # groups loop calculations into 16 (so loop actually iterates steps/16 times)
            )
            return advantages, advantages + traj_batch.value

        # used for the critic
        advantages, targets = _calculate_gae(traj_batch, last_val)

        # UPDATE NETWORK
        def _update_epoch(update_state, _unused):
            def _update_minbatch(train_state, batch_info):
                init_hstate, traj_batch, advantages, targets = batch_info

                def _loss_fn(params, init_hstate, traj_batch, gae, targets):
                    # RERUN NETWORK (replay the steps from the original recorded run, but get
                    # updated action probabilities and critic values from new current weights)
                    _, pi, value = network.apply(
                        params,
                        init_hstate.squeeze(),
                        (traj_batch.obs, traj_batch.done),
                    )

                    # how likely the recorded action is under the current policy
                    log_prob = pi.log_prob(traj_batch.action)

                    # CALCULATE VALUE LOSS (basically squared error)
                    value_pred_clipped = traj_batch.value + ( # clipping limits big change
                        value - traj_batch.value
                    ).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
                    value_losses = jnp.square(value - targets)
                    value_losses_clipped = jnp.square(value_pred_clipped - targets)
                    value_loss = (
                        0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()
                    )

                    # CALCULATE ACTOR LOSS
                    # ratio: how much more likely the action is under current policy compared to original (exp since they are log probabilities)
                    ratio = jnp.exp(log_prob - traj_batch.log_prob)
                    gae = (gae - gae.mean()) / (gae.std() + 1e-8) # make scale of gae more standard across minibatches

                    # bigger score here means better: if gae positive (generally means action improved situation more than expected),
                    # then higher ratio -> bigger score. if gae negative (action hurt situation more than expected), then smaller ratio
                    # reduces magnitude of negative score
                    loss_actor1 = ratio * gae
                    loss_actor2 = ( # same thing but clipped to reduce big change in helpful direction
                        jnp.clip(
                            ratio,
                            1.0 - config["CLIP_EPS"],
                            1.0 + config["CLIP_EPS"],
                        )
                        * gae
                    )
                    loss_actor = -jnp.minimum(loss_actor1, loss_actor2) # "-" to turn this into loss to minimize
                    loss_actor = loss_actor.mean()
                    
                    # entropy here is measure how how even the probabilities are (more even -> higher entropy)
                    entropy = pi.entropy().mean()

                    total_loss = (
                        loss_actor
                        + config["VF_COEF"] * value_loss
                        - config["ENT_COEF"] * entropy # small bonus for higher entropy encourages discovery
                    )
                    return total_loss, (value_loss, loss_actor, entropy)

                # differentiate first return of _loss_fn (total loss) wrt first argument (params)
                grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                loss_info, grads = grad_fn( # grads is derivative for each trainable number
                    train_state.params, init_hstate, traj_batch, advantages, targets
                )
                train_state = train_state.apply_gradients(grads=grads) # run optimizer rule tx (adam mostly), update weights
                return train_state, loss_info

            train_state, init_hstate, traj_batch, advantages, targets, rng = (
                update_state
            )
            rng, _rng = jax.random.split(rng)

            init_hstate = jnp.reshape(init_hstate, (1, config["NUM_ACTORS"], -1))
            batch = (
                init_hstate,
                traj_batch,
                advantages.squeeze(),
                targets.squeeze(),
            )

            # randomly shuffle all chefs
            permutation = jax.random.permutation(_rng, config["NUM_ACTORS"])
            shuffled_batch = jax.tree.map(
                lambda x: jnp.take(x, permutation, axis=1), batch
            )

            # group shuffled chefs into minibatches on axis 0 (since that's what scan will use)
            minibatches = jax.tree.map(
                lambda x: jnp.swapaxes(
                    jnp.reshape(
                        x,
                        [x.shape[0], config["NUM_MINIBATCHES"], -1]
                        + list(x.shape[2:]),
                    ),
                    1,
                    0,
                ),
                shuffled_batch,
            )

            # update weights from each minibatch
            train_state, loss_info = jax.lax.scan(
                _update_minbatch, train_state, minibatches
            )
            update_state = (
                train_state,
                init_hstate.squeeze(),
                traj_batch,
                advantages,
                targets,
                rng,
            )
            return update_state, loss_info

        update_state = (
            train_state,
            initial_hstate,
            traj_batch,
            advantages,
            targets,
            rng,
        )

        # shuffle chefs and update in minibatches UPDATE_EPOCHS times
        update_state, loss_info = jax.lax.scan(
            _update_epoch, update_state, None, config["UPDATE_EPOCHS"]
        )
        train_state = update_state[0]
        metric = traj_batch.info
        rng = update_state[-1]

        def callback(metric):
            wandb.log(metric)

        update_step = update_step + 1
        metric = jax.tree.map(lambda x: x.mean(), metric)
        metric["update_step"] = update_step
        metric["env_step"] = update_step * config["NUM_STEPS"] * config["NUM_ENVS"]
        if not metal_compat:
            # Metal cannot lower host callbacks; train.py logs returned rows instead.
            jax.debug.callback(callback, metric)

        runner_state = (
            train_state,
            env_state,
            last_obs,
            last_done,
            update_step,
            hstate,
            rng,
        )
        return runner_state, metric

    def run_updates(runner_state, num_updates):
        """Run `num_updates` PPO updates; num_updates must be a static int."""
        return jax.lax.scan(_update_step, runner_state, None, num_updates)

    return init_runner_state, run_updates


def make_train(config):
    """Upstream-compatible entry point: init, then run every update."""
    init_runner_state, run_updates = make_trainer(config)

    def train(rng):
        runner_state = init_runner_state(rng)
        runner_state, metric = run_updates(runner_state, config["NUM_UPDATES"])
        return {"runner_state": runner_state, "metrics": metric}

    return train
