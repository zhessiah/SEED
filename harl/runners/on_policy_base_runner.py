"""Base runner for on-policy algorithms."""

import time
import numpy as np
import torch
import setproctitle
from harl.common.valuenorm import ValueNorm
from harl.common.buffers.on_policy_actor_buffer import OnPolicyActorBuffer
from harl.common.buffers.on_policy_critic_buffer_ep import OnPolicyCriticBufferEP
from harl.common.buffers.on_policy_critic_buffer_fp import OnPolicyCriticBufferFP
from harl.algorithms.critics import CRITIC_REGISTRY
import os
import shutil
import atexit


from harl.algorithms.actors import ALGO_REGISTRY
from harl.algorithms.critics.v_critic import VCritic
from harl.utils.trans_tools import _t2n
from harl.utils.envs_tools import (
    make_eval_env,
    make_train_env,
    make_render_env,
    make_ms_env,
    set_seed,
    get_num_agents,
)
from harl.utils.models_tools import init_device
from harl.utils.configs_tools import init_dir, save_config
from harl.envs import LOGGER_REGISTRY
from harl.utils.envs_tools import check
from harl.utils.envs_tools import get_shape_from_obs_space, get_shape_from_act_space

class OnPolicyBaseRunner:
    """Base runner for on-policy algorithms."""

    def __init__(self, args, algo_args, env_args):
        """Initialize the OnPolicyBaseRunner class.
        Args:
            args: command-line arguments parsed by argparse. Three keys: algo, env, exp_name.
            algo_args: arguments related to algo, loaded from config file and updated with unparsed command-line arguments.
            env_args: arguments related to env, loaded from config file and updated with unparsed command-line arguments.
        """
        self.args = args
        self.algo_args = algo_args
        self.env_args = env_args
        
        # 用于标记训练是否正常完成
        self.training_completed = False
        self.run_dir = None

        self.hidden_sizes = algo_args["model"]["hidden_sizes"]
        self.rnn_hidden_size = self.hidden_sizes[-1]
        self.recurrent_n = algo_args["model"]["recurrent_n"]
        self.action_aggregation = algo_args["algo"]["action_aggregation"]
        self.state_type = env_args.get("state_type", "FP")  # TODO: global state type is changed here
        self.share_param = algo_args["algo"]["share_param"]
        self.fixed_order = algo_args["algo"]["fixed_order"]
        
        self._seq_strategy = args["seq_strategy"]
        self._use_cum_sequence = args["use_cum_sequence"]
        self._use_agent_block = args["use_agent_block"]
        self.block_num = args["block_num"]
        
        set_seed(algo_args["seed"])
        self.device = init_device(algo_args["device"])
        
        self.tpdv = dict(dtype=torch.float32, device=self.device)
        
        if not self.algo_args["render"]["use_render"]:  # train, not render
            self.run_dir, self.log_dir, self.save_dir, self.writter = init_dir(
                args["env"],
                env_args,
                args["algo"],
                args["exp_name"],
                algo_args["seed"]["seed"],
                logger_path=algo_args["logger"]["log_dir"],
            )                
            save_config(args, algo_args, env_args, self.run_dir)
            
            # 注册清理函数，在异常退出时删除训练文件
            atexit.register(self._cleanup_on_error)
        # set the title of the process
        setproctitle.setproctitle(
            str(args["algo"]) + "-" + str(args["env"]) + "-" + str(args["exp_name"])
        )

        # set the config of env
        if self.algo_args["render"]["use_render"]:  # make envs for rendering
            (
                self.envs,
                self.manual_render,
                self.manual_expand_dims,
                self.manual_delay,
                self.env_num,
            ) = make_render_env(args["env"], algo_args["seed"]["seed"], env_args)
        else:  # make envs for training, multi-sampling and evaluation
            self.envs = make_train_env(
                args["env"],
                algo_args["seed"]["seed"],
                algo_args["train"]["n_rollout_threads"],
                env_args,
            )
            self.ms_envs = make_ms_env(
                args["env"],
                algo_args["seed"]["seed"],
                algo_args["train"]["n_rollout_threads"],
                env_args,
            )
            self.eval_envs = (
                make_eval_env(
                    args["env"],
                    algo_args["seed"]["seed"],
                    algo_args["eval"]["n_eval_rollout_threads"],
                    env_args,
                )
                if algo_args["eval"]["use_eval"]
                else None
            )
        
        #TODO: agent num is got here
        self.num_agents = get_num_agents(args["env"], env_args, self.envs)
        
        args["num_agents"] = self.num_agents
        
        algo_args["model"]["num_agents"] = self.num_agents
        
        if self.envs.action_space[0].__class__.__name__ == "Discrete":
            algo_args["model"]["action_dim"] = self.envs.action_space[0].n
        elif self.envs.action_space[0].__class__.__name__ == "Box":
            algo_args["model"]["action_dim"] = self.envs.action_space[0].shape[0]
        elif self.envs.action_space[0].__class__.__name__ == "MultiDiscrete":
            self.multidiscrete_action = True
            algo_args["model"]["action_dim"] = self.envs.action_space[0].nvec[0]
        
        
        print("share_observation_space: ", self.envs.share_observation_space)
        print("observation_space: ", self.envs.observation_space)
        print("action_space: ", self.envs.action_space)

        # get obs dim
        obs_shape = get_shape_from_obs_space(self.envs.observation_space[0])
        if isinstance(obs_shape[-1], list):
            obs_shape = obs_shape[:1]
        obs_dim = obs_shape[0]
        algo_args["model"]["obs_dim"] = obs_dim
        # init actor
        if self.share_param:
            self.actor = []
            agent = ALGO_REGISTRY[args["algo"]](
                {**algo_args["model"], **algo_args["algo"]},
                self.envs.observation_space[0],
                self.envs.action_space[0],
                device=self.device,
            )
            self.actor.append(agent)
            for agent_id in range(1, self.num_agents):
                assert (
                    self.envs.observation_space[agent_id]
                    == self.envs.observation_space[0]
                ), "Agents have heterogeneous observation spaces, parameter sharing is not valid."
                assert (
                    self.envs.action_space[agent_id] == self.envs.action_space[0]
                ), "Agents have heterogeneous action spaces, parameter sharing is not valid."
                self.actor.append(self.actor[0])
        else: # heterogeneous agents
            self.actor = []
            for agent_id in range(self.num_agents):
                agent = ALGO_REGISTRY[args["algo"]](
                    {**algo_args["model"], **algo_args["algo"]},
                    self.envs.observation_space[agent_id],
                    self.envs.action_space[agent_id],
                    device=self.device,
                )  # algo_args: happo.yaml, in algos_cfgs
                self.actor.append(agent) # each agent contains an actor and an Adam
                
                
            
            
        if self.algo_args["render"]["use_render"] is False:  # train, not render
            self.actor_buffer = []
            for agent_id in range(self.num_agents):
                ac_bu = OnPolicyActorBuffer(
                    {**algo_args["train"], **algo_args["model"]},
                    self.envs.observation_space[agent_id],
                    self.envs.action_space[agent_id],
                )
                self.actor_buffer.append(ac_bu)

            share_observation_space = self.envs.share_observation_space[0]
            
            # init critic
            self.critic = CRITIC_REGISTRY[args["algo"]](
                {**algo_args["model"], **algo_args["algo"]},
                share_observation_space,
                device=self.device,
            )
            
            
            if self.state_type == "EP":
                # EP stands for Environment Provided, as phrased by MAPPO paper.
                # In EP, the global states for all agents are the same.
                self.critic_buffer = OnPolicyCriticBufferEP(
                    {**algo_args["train"], **algo_args["model"], **algo_args["algo"]},
                    share_observation_space,
                )
            elif self.state_type == "FP":
                # FP stands for Feature Pruned, as phrased by MAPPO paper.
                # In FP, the global states for all agents are different, and thus needs the dimension of the number of agents.
                self.critic_buffer = OnPolicyCriticBufferFP(
                    {**algo_args["train"], **algo_args["model"], **algo_args["algo"]},
                    share_observation_space,
                    self.num_agents,
                )
            else:
                raise NotImplementedError

            if self.algo_args["train"]["use_valuenorm"] is True:
                self.value_normalizer = ValueNorm(1, device=self.device)
            else:
                self.value_normalizer = None

            self.logger = LOGGER_REGISTRY[args["env"]](
                args, algo_args, env_args, self.num_agents, self.writter, self.run_dir
            )
            
            
        if self.algo_args["train"]["model_dir"] is not None:  # restore model
            self.restore()

    def run(self):
        """Run the training (or rendering) pipeline."""
        if self.algo_args["render"]["use_render"] is True:
            self.render()
            return
        print("start running")
        
        try:
            self.warmup()

            episodes = (
                int(self.algo_args["train"]["num_env_steps"])
                // self.algo_args["train"]["episode_length"]
                // self.algo_args["train"]["n_rollout_threads"]
            )

            self.logger.init(episodes)  # logger callback at the beginning of training

            for episode in range(1, episodes + 1):
                
                    
                
                if self.algo_args["train"][
                    "use_linear_lr_decay"
                ]:  # linear decay of learning rate (default: false)
                    if self.share_param:
                        self.actor[0].lr_decay(episode, episodes)
                    else:
                        for agent_id in range(self.num_agents):
                            self.actor[agent_id].lr_decay(episode, episodes)
                    self.critic.lr_decay(episode, episodes)
                self.logger.episode_init(
                    episode
                )  # logger callback at the beginning of each episode

                self.prep_rollout()  # change to eval mode to generate initial rollout of this episode
                for step in range(self.algo_args["train"]["episode_length"]):
                    # print("Now step:", step)
                    # Sample actions from actors and values from critics
                    (
                        values, # v_t, (n_rollout_threads, n_agents, 1)
                        value_expectation,
                        value_stds,
                        actions,
                        action_log_probs,
                        rnn_states,
                        rnn_states_critic,
                    ) = self.collect(step)
                    # actions: (n_rollout_threads, n_agents, action_dim)
                    (
                        obs,
                        share_obs,
                        rewards,
                        dones,
                        infos,
                        available_actions,
                    ) = self.envs.step(actions)

                    # obs: (n_rollout_threads, n_agents, obs_dim) actually it is the obs from t+1
                    # share_obs: (n_rollout_threads, n_agents, share_obs_dim)
                    # rewards: (n_rollout_threads, n_agents, 1)
                    # dones: (n_rollout_threads, n_agents)
                    # infos: (n_rollout_threads)
                    # available_actions: (n_rollout_threads, ) of None or (n_rollout_threads, n_agents, action_number)
                    if self.args['reward_perturb']:
                        scaling_factors = np.random.uniform(
                            low = 1 - self.args['reward_eps'],
                            high = 1 + self.args['reward_eps'],
                            size=rewards.shape
                        )
                        rewards = rewards * scaling_factors
                    data = (
                        obs,
                        share_obs,
                        rewards,
                        dones,
                        infos,
                        available_actions,
                        values,
                        value_expectation,
                        value_stds,
                        actions,
                        action_log_probs,
                        rnn_states,
                        rnn_states_critic,
                    )

                    self.logger.per_step(data)  # logger callback at each step

                    self.insert(data)  # insert data into buffer

                # after an episode, compute return and update network
                self.compute()
                self.prep_training()  # change to train mode

                actor_train_infos, critic_train_info = self.train() # update network

                # log information
                if episode % self.algo_args["train"]["log_interval"] == 0:
                    self.logger.episode_log(
                        actor_train_infos,
                        critic_train_info,
                        self.actor_buffer,
                        self.critic_buffer,
                    )

                # eval
                if episode % self.algo_args["train"]["eval_interval"] == 0:
                    if self.algo_args["eval"]["use_eval"]:
                        # if episode >= episodes // 3 and episode <= episodes // 3 * 2 and self.args['perturb']:
                        # if self.args['perturb']:
                        #     for i in range(self.num_agents):
                        #         self.actor[i].actor.perturb = True
                        # else:
                        #     for i in range(self.num_agents):
                        #         self.actor[i].actor.perturb = False
                        self.prep_rollout()
                        self.eval()
                        
                    self.save()

                self.after_update()
            
            # 训练正常完成，标记为True
            self.training_completed = True
            print("Training completed successfully!")
            
        except Exception as e:
            print(f"Training terminated with error: {e}")
            print("Cleaning up training files...")
            self._cleanup_training_files()
            raise  # 重新抛出异常以便调试

    def warmup(self):
        """Warm up the replay buffer."""
        # reset env
        # obs is local observation, share_obs is global observation
        obs, share_obs, available_actions = self.envs.reset()
        # replay buffer
        for agent_id in range(self.num_agents):
            self.actor_buffer[agent_id].obs[0] = obs[:, agent_id].copy()
            if self.actor_buffer[agent_id].available_actions is not None:
                self.actor_buffer[agent_id].available_actions[0] = available_actions[
                    :, agent_id
                ].copy()
        if self.state_type == "EP":
            self.critic_buffer.share_obs[0] = share_obs[:, 0].copy()
        elif self.state_type == "FP":
            self.critic_buffer.share_obs[0] = share_obs.copy()

    @torch.no_grad()
    def collect(self, step): # TODO: collect actions and values from actors and critics
        """Collect actions and values from actors and critics.
        Args:
            step: step in the episode.
        Returns:
            values, actions, action_log_probs, rnn_states, rnn_states_critic
        """
        # collect actions, action_log_probs, rnn_states from n actors
        action_collector = []
        action_log_prob_collector = []
        rnn_state_collector = []
        
        #TODO: here need to get the action of agent_id's parents, as the input parameters of get_actions
        
        cent_obs = self.critic_buffer.share_obs[step]
        self.n_agents = self.args["num_agents"]
        self.n_rollout_threads = cent_obs.shape[0]
        # self.n_rollout_threads, num_agents, num_agents
        
                
        # update the agent order
        
        # agent_order = self.generate_order(step)
        
        
        # TODO: consider the influence of different threads, maybe a good way is to set n_rollout_threads = 1
        for agent_id in range(self.num_agents):
            action, action_log_prob, rnn_state = self.actor[agent_id].get_actions(
                self.actor_buffer[agent_id].obs[step],
                self.actor_buffer[agent_id].rnn_states[step],
                self.actor_buffer[agent_id].masks[step],
                self.actor_buffer[agent_id].available_actions[step]
                if self.actor_buffer[agent_id].available_actions is not None
                else None,
            )
            action_collector.append(_t2n(action))
            action_log_prob_collector.append(_t2n(action_log_prob))
            rnn_state_collector.append(_t2n(rnn_state))
        # (n_agents, n_rollout_threads, dim) -> (n_rollout_threads, n_agents, dim)
        actions = np.array(action_collector).transpose(1, 0, 2)
        action_log_probs = np.array(action_log_prob_collector).transpose(1, 0, 2)
        rnn_states = np.array(rnn_state_collector).transpose(1, 0, 2, 3)

        # collect values, rnn_states_critic from 1 critic
        if self.state_type == "EP":
            value, value_mean, value_std, rnn_state_critic = self.critic.get_values(
                self.critic_buffer.share_obs[step],
                self.critic_buffer.rnn_states_critic[step],
                self.critic_buffer.masks[step],
            )
            # (n_rollout_threads, dim)
            values = _t2n(value)
            rnn_states_critic = _t2n(rnn_state_critic)
        elif self.state_type == "FP":
            value, value_mean, value_std, rnn_state_critic = self.critic.get_values(
                np.concatenate(self.critic_buffer.share_obs[step]),
                np.concatenate(self.critic_buffer.rnn_states_critic[step]),
                np.concatenate(self.critic_buffer.masks[step]),
            )  # concatenate (n_rollout_threads, n_agents, 1) into (n_rollout_threads * n_agents, 1)
            # split (n_rollout_threads * n_agents, 1) into (n_rollout_threads, n_agents, 1)
            
            
            
            values = np.array(
                np.split(_t2n(value), self.algo_args["train"]["n_rollout_threads"])
            )
            if value_mean is not None:
                value_mean = np.array(
                    np.split(_t2n(value_mean), self.algo_args["train"]["n_rollout_threads"])
                )
            if value_std is not None:
                value_std = np.array(
                    np.split(_t2n(value_std), self.algo_args["train"]["n_rollout_threads"])
                )
            rnn_states_critic = np.array(
                np.split(
                    _t2n(rnn_state_critic), self.algo_args["train"]["n_rollout_threads"]
                )
            )

        return values, value_mean, value_std, actions, action_log_probs, rnn_states, rnn_states_critic

    def insert(self, data):
        """Insert data into buffer."""
        # TODO: data is got here to update graph actor
        (
            obs,  # (n_rollout_threads, n_agents, obs_dim)
            share_obs,  # (n_rollout_threads, n_agents, share_obs_dim)
            rewards,  # (n_rollout_threads, n_agents, 1)
            dones,  # (n_rollout_threads, n_agents)
            infos,  # type: list, shape: (n_rollout_threads, n_agents)
            available_actions,  # (n_rollout_threads, ) of None or (n_rollout_threads, n_agents, action_number)
            values,  # EP: (n_rollout_threads, dim), FP: (n_rollout_threads, n_agents, dim)
            value_expectation, # EP: (n_rollout_threads, dim), FP: (n_rollout_threads, n_agents, dim)
            value_stds, # EP: (n_rollout_threads, dim), FP: (n_rollout_threads, n_agents, dim)
            actions,  # (n_rollout_threads, n_agents, action_dim)
            action_log_probs,  # (n_rollout_threads, n_agents, action_dim)
            rnn_states,  # (n_rollout_threads, n_agents, dim)
            rnn_states_critic,  # EP: (n_rollout_threads, dim), FP: (n_rollout_threads, n_agents, dim)
        ) = data

        dones_env = np.all(dones, axis=1)  # if all agents are done, then env is done
        rnn_states[
            dones_env == True
        ] = np.zeros(  # if env is done, then reset rnn_state to all zero
            (
                (dones_env == True).sum(),
                self.num_agents,
                self.recurrent_n,
                self.rnn_hidden_size,
            ),
            dtype=np.float32,
        )

        # If env is done, then reset rnn_state_critic to all zero
        if self.state_type == "EP":
            rnn_states_critic[dones_env == True] = np.zeros(
                ((dones_env == True).sum(), self.recurrent_n, self.rnn_hidden_size),
                dtype=np.float32,
            )
        elif self.state_type == "FP":
            rnn_states_critic[dones_env == True] = np.zeros(
                (
                    (dones_env == True).sum(),
                    self.num_agents,
                    self.recurrent_n,
                    self.rnn_hidden_size,
                ),
                dtype=np.float32,
            )

        # masks use 0 to mask out threads that just finish.
        # this is used for denoting at which point should rnn state be reset
        masks = np.ones(
            (self.algo_args["train"]["n_rollout_threads"], self.num_agents, 1),
            dtype=np.float32,
        )
        masks[dones_env == True] = np.zeros(
            ((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32
        )

        # active_masks use 0 to mask out agents that have died
        active_masks = np.ones(
            (self.algo_args["train"]["n_rollout_threads"], self.num_agents, 1),
            dtype=np.float32,
        )
        active_masks[dones == True] = np.zeros(
            ((dones == True).sum(), 1), dtype=np.float32
        )
        active_masks[dones_env == True] = np.ones(
            ((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32
        )

        # bad_masks use 0 to denote truncation and 1 to denote termination
        if self.state_type == "EP":
            bad_masks = np.array(
                [
                    [0.0]
                    if "bad_transition" in info[0].keys()
                    and info[0]["bad_transition"] == True
                    else [1.0]
                    for info in infos
                ]
            )
        elif self.state_type == "FP":
            bad_masks = np.array(
                [
                    [
                        [0.0]
                        if "bad_transition" in info[agent_id].keys()
                        and info[agent_id]["bad_transition"] == True
                        else [1.0]
                        for agent_id in range(self.num_agents)
                    ]
                    for info in infos
                ]
            )

        for agent_id in range(self.num_agents):
            self.actor_buffer[agent_id].insert(
                obs[:, agent_id],
                rnn_states[:, agent_id],
                actions[:, agent_id],
                action_log_probs[:, agent_id],
                masks[:, agent_id],
                active_masks[:, agent_id],
                available_actions[:, agent_id]
                if available_actions[0] is not None
                else None,
            )

        if self.state_type == "EP":
            self.critic_buffer.insert(
                share_obs[:, 0],
                rnn_states_critic,
                values,
                value_expectation, 
                value_stds, 
                rewards[:, 0],
                masks[:, 0],
                bad_masks,
            )
        elif self.state_type == "FP":
            self.critic_buffer.insert(
                share_obs, rnn_states_critic, values, value_expectation, value_stds, rewards, masks, bad_masks
            )
        # self.graph_actor_buffer.insert(obs, rnn_states, actions, 
        #                                action_log_probs, masks, active_masks, 
        #                                available_actions if available_actions[0] is not None
        #                                 else None,)

    @torch.no_grad()
    def compute(self):
        """Compute returns and advantages.
        Compute critic evaluation of the last state,
        and then let buffer compute returns, which will be used during training.
        """
        if self.state_type == "EP":
            next_value, _ = self.critic.get_values(
                self.critic_buffer.share_obs[-1],
                self.critic_buffer.rnn_states_critic[-1],
                self.critic_buffer.masks[-1],
            )
            next_value = _t2n(next_value)
        elif self.state_type == "FP":
            next_value, _, _, _ = self.critic.get_values(
                np.concatenate(self.critic_buffer.share_obs[-1]),
                np.concatenate(self.critic_buffer.rnn_states_critic[-1]),
                np.concatenate(self.critic_buffer.masks[-1]),
            )
            next_value = np.array(
                np.split(_t2n(next_value), self.algo_args["train"]["n_rollout_threads"])
            )
            
        # next_value: V(s_{t+n}), the value of last state (self.critic_buffer.share_obs[-1])
        if self.args['algo'] == 'SEED':
            self.critic_buffer.compute_returns_by_expectation(next_value, self.value_normalizer)
        else:
            self.critic_buffer.compute_returns(next_value, self.value_normalizer)

    def train(self):
        """Train the model."""
        raise NotImplementedError

    def after_update(self):
        """Do the necessary data operations after an update.
        After an update, copy the data at the last step to the first position of the buffer.
        This will be used for then generating new actions.
        """
        for agent_id in range(self.num_agents):
            self.actor_buffer[agent_id].after_update()
        self.critic_buffer.after_update()

    @torch.no_grad()
    def eval(self):
        """Evaluate the model."""
        self.logger.eval_init()  # logger callback at the beginning of evaluation
        eval_episode = 0

        eval_obs, eval_share_obs, eval_available_actions = self.eval_envs.reset()

        eval_rnn_states = np.zeros(
            (
                self.algo_args["eval"]["n_eval_rollout_threads"],
                self.num_agents,
                self.recurrent_n,
                self.rnn_hidden_size,
            ),
            dtype=np.float32,
        )
        eval_masks = np.ones(
            (self.algo_args["eval"]["n_eval_rollout_threads"], self.num_agents, 1),
            dtype=np.float32,
        )

        while True:
            eval_actions_collector = []
            for agent_id in range(self.num_agents):
                eval_actions, temp_rnn_state = self.actor[agent_id].act(
                    eval_obs[:, agent_id],
                    eval_rnn_states[:, agent_id],
                    eval_masks[:, agent_id],
                    eval_available_actions[:, agent_id]
                    if eval_available_actions[0] is not None
                    else None,
                    deterministic=False,
                )
                eval_rnn_states[:, agent_id] = _t2n(temp_rnn_state)
                eval_actions_collector.append(_t2n(eval_actions))

            eval_actions = np.array(eval_actions_collector).transpose(1, 0, 2)

            (
                eval_obs,
                eval_share_obs,
                eval_rewards,
                eval_dones,
                eval_infos,
                eval_available_actions,
            ) = self.eval_envs.step(eval_actions)
            eval_data = (
                eval_obs,
                eval_share_obs,
                eval_rewards,
                eval_dones,
                eval_infos,
                eval_available_actions,
            )
            self.logger.eval_per_step(
                eval_data
            )  # logger callback at each step of evaluation

            eval_dones_env = np.all(eval_dones, axis=1)

            eval_rnn_states[
                eval_dones_env == True
            ] = np.zeros(  # if env is done, then reset rnn_state to all zero
                (
                    (eval_dones_env == True).sum(),
                    self.num_agents,
                    self.recurrent_n,
                    self.rnn_hidden_size,
                ),
                dtype=np.float32,
            )

            eval_masks = np.ones(
                (self.algo_args["eval"]["n_eval_rollout_threads"], self.num_agents, 1),
                dtype=np.float32,
            )
            eval_masks[eval_dones_env == True] = np.zeros(
                ((eval_dones_env == True).sum(), self.num_agents, 1), dtype=np.float32
            )

            for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
                if eval_dones_env[eval_i]:
                    eval_episode += 1
                    self.logger.eval_thread_done(
                        eval_i
                    )  # logger callback when an episode is done

            if eval_episode >= self.algo_args["eval"]["eval_episodes"]:
                self.logger.eval_log(
                    eval_episode
                )  # logger callback at the end of evaluation
                break

    @torch.no_grad()
    def render(self):
        """Render the model."""
        print("start rendering")
        output_dir = "render_logs"
        if self.manual_expand_dims:
            # this env needs manual expansion of the num_of_parallel_envs dimension
            for _ in range(self.algo_args["render"]["render_episodes"]):
                eval_obs, _, eval_available_actions = self.envs.reset()
                eval_obs = np.expand_dims(np.array(eval_obs), axis=0)
                eval_available_actions = (
                    np.expand_dims(np.array(eval_available_actions), axis=0)
                    if eval_available_actions is not None
                    else None
                )
                eval_rnn_states = np.zeros(
                    (
                        self.env_num,
                        self.num_agents,
                        self.recurrent_n,
                        self.rnn_hidden_size,
                    ),
                    dtype=np.float32,
                )
                eval_masks = np.ones(
                    (self.env_num, self.num_agents, 1), dtype=np.float32
                )
                rewards = 0
                while True:
                    eval_actions_collector = []
                    for agent_id in range(self.num_agents):
                        eval_actions, temp_rnn_state = self.actor[agent_id].act(
                            eval_obs[:, agent_id],
                            eval_rnn_states[:, agent_id],
                            eval_masks[:, agent_id],
                            eval_available_actions[:, agent_id]
                            if eval_available_actions is not None
                            else None,
                            deterministic=False,
                        )
                        eval_rnn_states[:, agent_id] = _t2n(temp_rnn_state)
                        eval_actions_collector.append(_t2n(eval_actions))
                    eval_actions = np.array(eval_actions_collector).transpose(1, 0, 2)
                    (
                        eval_obs,
                        _,
                        eval_rewards,
                        eval_dones,
                        _,
                        eval_available_actions,
                    ) = self.envs.step(eval_actions[0])
                    
                    
                    flat_actions = np.concatenate([eval_actions[0][i][: self.envs.true_action_space[i].low.shape[0]] for i in range(self.envs.n_agents)])
                    
                    with open(os.path.join(output_dir, "{}.txt".format(self.envs.args.scenario)), "a") as f:
                        f.write(",".join(map(str, flat_actions)) + "\n")
                    
                    
                    rewards += eval_rewards[0][0]
                    eval_obs = np.expand_dims(np.array(eval_obs), axis=0)
                    eval_available_actions = (
                        np.expand_dims(np.array(eval_available_actions), axis=0)
                        if eval_available_actions is not None
                        else None
                    )
                    # if self.manual_render:
                    #     self.envs.render()
                    if self.manual_delay:
                        time.sleep(0.1)
                    if eval_dones[0]:
                        print(f"total reward of this episode: {rewards}")
                        break
        else:
            # this env does not need manual expansion of the num_of_parallel_envs dimension
            # such as dexhands, which instantiates a parallel env of 64 pair of hands
            for _ in range(self.algo_args["render"]["render_episodes"]):
                eval_obs, _, eval_available_actions = self.envs.reset()
                eval_rnn_states = np.zeros(
                    (
                        self.env_num,
                        self.num_agents,
                        self.recurrent_n,
                        self.rnn_hidden_size,
                    ),
                    dtype=np.float32,
                )
                eval_masks = np.ones(
                    (self.env_num, self.num_agents, 1), dtype=np.float32
                )
                rewards = 0
                while True:
                    eval_actions_collector = []
                    for agent_id in range(self.num_agents):
                        eval_actions, temp_rnn_state = self.actor[agent_id].act(
                            eval_obs[:, agent_id],
                            eval_rnn_states[:, agent_id],
                            eval_masks[:, agent_id],
                            eval_available_actions[:, agent_id]
                            if eval_available_actions[0] is not None
                            else None,
                            deterministic=False,
                        )
                        eval_rnn_states[:, agent_id] = _t2n(temp_rnn_state)
                        eval_actions_collector.append(_t2n(eval_actions))
                    eval_actions = np.array(eval_actions_collector).transpose(1, 0, 2)
                    (
                        eval_obs,
                        _,
                        eval_rewards,
                        eval_dones,
                        _,
                        eval_available_actions,
                    ) = self.envs.step(eval_actions)
                    rewards += eval_rewards[0][0][0]
                    if self.manual_render:
                        self.envs.render()
                    if self.manual_delay:
                        time.sleep(0.1)
                    if eval_dones[0][0]:
                        print(f"total reward of this episode: {rewards}")
                        break
        if "smac" in self.args["env"]:  # replay for smac, no rendering
            if "v2" in self.args["env"]:
                self.envs.env.save_replay()
            else:
                self.envs.save_replay()

    def prep_rollout(self):
        """Prepare for rollout."""
        for agent_id in range(self.num_agents):
            self.actor[agent_id].prep_rollout()
        self.critic.prep_rollout()
        # self.graph_actor.prep_rollout()

    def prep_training(self):
        """Prepare for training."""
        for agent_id in range(self.num_agents):
            self.actor[agent_id].prep_training()
        self.critic.prep_training()
        # self.graph_actor.prep_training()

    def save(self):
        """Save model parameters."""
        for agent_id in range(self.num_agents):
            policy_actor = self.actor[agent_id].actor
            torch.save(
                policy_actor.state_dict(),
                str(self.save_dir) + "/actor_agent" + str(agent_id) + ".pt",
            )
        policy_critic = self.critic.critic
        torch.save(
            policy_critic.state_dict(), str(self.save_dir) + "/critic_agent" + ".pt"
        )
        # save graph actor
        # torch.save(self.graph_actor.state_dict(), str(self.save_dir) + "/graph_actor.pt")
        if self.value_normalizer is not None:
            torch.save(
                self.value_normalizer.state_dict(),
                str(self.save_dir) + "/value_normalizer" + ".pt",
            )

    def restore(self):
        """Restore model parameters."""
        for agent_id in range(self.num_agents):
            policy_actor_state_dict = torch.load(
                os.getcwd() + '/' +
                str(self.algo_args["train"]["model_dir"])
                + "/models/actor_agent"
                + str(agent_id)
                + ".pt"
            )
            self.actor[agent_id].actor.load_state_dict(policy_actor_state_dict)
        if not self.algo_args["render"]["use_render"]:
            policy_critic_state_dict = torch.load(
                str(self.algo_args["train"]["model_dir"]) + "/critic_agent" + ".pt"
            )
            self.critic.critic.load_state_dict(policy_critic_state_dict)
            if self.value_normalizer is not None:
                value_normalizer_state_dict = torch.load(
                    str(self.algo_args["train"]["model_dir"])
                    + "/value_normalizer"
                    + ".pt"
                )
                self.value_normalizer.load_state_dict(value_normalizer_state_dict)

    def close(self):
        """Close environment, writter, and logger."""
        if self.algo_args["render"]["use_render"]:
            self.envs.close()
        else:
            self.envs.close()
            if self.algo_args["eval"]["use_eval"] and self.eval_envs is not self.envs:
                self.eval_envs.close()
            self.writter.export_scalars_to_json(str(self.log_dir + "/summary.json"))
            self.writter.close()
            self.logger.close()
    
    def _cleanup_training_files(self):
        """删除当前训练保存的所有文件"""
        if self.run_dir and os.path.exists(self.run_dir):
            try:
                shutil.rmtree(self.run_dir)
                print(f"Deleted training directory: {self.run_dir}")
            except Exception as e:
                print(f"Failed to delete training directory: {e}")
    
    def _cleanup_on_error(self):
        """在程序异常退出时自动清理"""
        if not self.training_completed and self.run_dir:
            print("Detected abnormal termination. Cleaning up training files...")
            self._cleanup_training_files()
            
            
    def _get_agent_sequence(self,
                            advantages: np.ndarray) -> np.ndarray:
        # TODO: other sequence generation rule
        seq = None
        if "random" in self._seq_strategy:
            seq = np.random.permutation(self.num_agents) # generate a random sequence
        if "cyclic" in self._seq_strategy:
            seq = np.arange(self.num_agents) # generate from 0 - n-1
        if "greedy" in self._seq_strategy:
            assert self.critic_buffer is not None, "buffer is needed in (semi-)greedy strategy"
            # shape: len, thread, agent, feature -> len*thread, agent, feature
            advantages = advantages.reshape(-1, *advantages.shape[2:])
            value_preds = self.critic_buffer.value_preds[:-1].reshape(
                -1, *self.critic_buffer.value_preds[:-1].shape[2:])

            # DONE: the ratios may be producted ratios
            # TODO: process the ratios
            # if ratios is not None and "_r" in self._seq_strategy:
            #     # DONE: back to linear
            #     ratios = ratios.reshape(-1, *ratios.shape[2:])
            #     # FAILED: try variants
            #     advantages = advantages * ratios
            #     # advantages = advantages * np.clip(ratios, 1 - self.clip_param,
            #     #                                   1 + self.clip_param)
            #     # print("_r")

            score = np.abs(advantages / value_preds)
            score = np.mean(score, axis=0)  # shape: agent, feature
            score = np.sum(score, axis=score.shape[1:])  # shape: agent
            id_scores = [(_i, _s)
                         for (_i, _s) in zip(range(self.num_agents), score)]
            to_reverse = not ("reverse" in self._seq_strategy)
            id_scores = sorted(id_scores, key=lambda i_s: i_s[1], reverse=to_reverse)

            if "greedy" in self._seq_strategy:
                if "semi" in self._seq_strategy:
                    # other startegies
                    seq = []
                    a_i = 0
                    while a_i < self.num_agents:
                        seq.append(id_scores[0][0])
                        id_scores.pop(0)
                        a_i += 1
                        if len(id_scores) > 0:
                            next_i = np.random.choice(len(id_scores))
                            seq.append(id_scores[next_i][0])
                            id_scores.pop(next_i)
                            a_i += 1
                    seq = np.array(seq)
                else:
                    seq = np.array([i_s[0] for i_s in id_scores])
        if seq is None:
            raise NotImplementedError(
                "Not implemented agent sequence generation rule")
        # if self._use_agent_block:
        #     _seq = np.array_split(seq, self.block_num)
        #     if self._use_cum_sequence:
        #         # assert self._share_policy
        #         seq = []
        #         for s_i in range(len(_seq)):
        #             seq.append(np.concatenate(_seq[:s_i + 1]))
        #     else:
        #         seq = _seq
        # else:
        #     _seq = seq
        #     if self._use_cum_sequence:
        #         seq = []
        #         for s_i in range(len(_seq)):
        #             seq.append(np.concatenate(_seq[:s_i + 1]))
        #     else:
        #         seq = _seq.reshape(-1, 1)
        return seq


