"""Runner for on-policy HARL algorithms."""
import numpy as np
import torch
from harl.utils.trans_tools import _t2n
from harl.runners.on_policy_base_runner import OnPolicyBaseRunner



class OnPolicyHARunner(OnPolicyBaseRunner):
    """Runner for on-policy HA algorithms."""


    def train(self):
        """Train the model."""
        actor_train_infos = []

        # factor is used for considering updates made by previous agents
        factor = np.ones(
            (
                self.algo_args["train"]["episode_length"],
                self.algo_args["train"]["n_rollout_threads"],
                1,
            ),
            dtype=np.float32,
        )

        # compute advantages by gae
        # returns is estimated by n-step return (r + gamma * r_{t+1} + gamma^2 * r_{t+2} + ... + gamma^{n-1} * r_{t+n-1})
        # value_preds is estimated by critic network (V(s))
        # if a2po, use weighted_returns
        
        returns = self.critic_buffer.returns[:-1]
        if self.value_normalizer is not None:
            advantages = returns - self.value_normalizer.denormalize(self.critic_buffer.value_preds[:-1])
        else:
            advantages = (
                returns - self.critic_buffer.value_preds[:-1]
            )
        # advantages:(episode_length, n_rollout_threads, num_agents, 1)
        
                
        # normalize advantages for FP
        if self.state_type == "FP": #TODO: whether set optimal here
            active_masks_collector = [
                self.actor_buffer[i].active_masks for i in range(self.num_agents)
            ]
            active_masks_array = np.stack(active_masks_collector, axis=2)
            advantages_copy = advantages.copy()
            advantages_copy[active_masks_array[:-1] == 0.0] = np.nan
            mean_advantages = np.nanmean(advantages_copy)
            std_advantages = np.nanstd(advantages_copy)
            advantages = (advantages - mean_advantages) / (std_advantages + 1e-5)

        
        
        #TODO: agent update order
        # if self.fixed_order:
        #     agent_order = list(range(self.num_agents))
        # else:
        #     agent_order = list(torch.randperm(self.num_agents).numpy())
        
        # agent_order = self.generate_order(self.algo_args["train"]["episode_length"]) # last step
        
        # update each actor
        seq_advatages = advantages        
        agent_order = self._get_agent_sequence(seq_advatages)
        for agent_id in agent_order:
            self.actor_buffer[agent_id].update_factor(
                factor
            )  # current actor save factor

            # the following reshaping combines the first two dimensions (i.e. episode_length and n_rollout_threads) to form a batch
            available_actions = (
                None
                if self.actor_buffer[agent_id].available_actions is None
                else self.actor_buffer[agent_id]
                .available_actions[:-1]
                .reshape(-1, *self.actor_buffer[agent_id].available_actions.shape[2:])
            )

            # compute action log probs for the actor before update.
            old_actions_logprob, _, _ = self.actor[agent_id].evaluate_actions(
                self.actor_buffer[agent_id]
                .obs[:-1]
                .reshape(-1, *self.actor_buffer[agent_id].obs.shape[2:]),
                self.actor_buffer[agent_id]
                .rnn_states[0:1]
                .reshape(-1, *self.actor_buffer[agent_id].rnn_states.shape[2:]),
                self.actor_buffer[agent_id].actions.reshape(
                    -1, *self.actor_buffer[agent_id].actions.shape[2:]
                ),
                self.actor_buffer[agent_id]
                .masks[:-1]
                .reshape(-1, *self.actor_buffer[agent_id].masks.shape[2:]),
                available_actions,
                self.actor_buffer[agent_id]
                .active_masks[:-1]
                .reshape(-1, *self.actor_buffer[agent_id].active_masks.shape[2:]),
                self.critic_buffer.value_stds[:-1,:,agent_id].reshape(-1, 1)
            )

            # update actor (train function is implemented in each algorithm)
            if self.state_type == "EP": # default, except for smac
                # advantages:(episode_length, n_rollout_threads, 1)
                actor_train_info = self.actor[agent_id].train(
                    self.actor_buffer[agent_id], advantages.copy(), "EP"
                )
            elif self.state_type == "FP": # smac is FP
                actor_train_info = self.actor[agent_id].train(
                    self.actor_buffer[agent_id], advantages[:, :, agent_id].copy(), "FP"
                    # note here advantage is (episode_length, n_rollout_threads, num_agents, 1)
                    # use i-th agent's advantage
                )

            # compute action log probs for updated agent
            new_actions_logprob, _, _ = self.actor[agent_id].evaluate_actions(
                self.actor_buffer[agent_id]
                .obs[:-1]
                .reshape(-1, *self.actor_buffer[agent_id].obs.shape[2:]),
                self.actor_buffer[agent_id]
                .rnn_states[0:1]
                .reshape(-1, *self.actor_buffer[agent_id].rnn_states.shape[2:]),
                self.actor_buffer[agent_id].actions.reshape(
                    -1, *self.actor_buffer[agent_id].actions.shape[2:]
                ),
                self.actor_buffer[agent_id]
                .masks[:-1]
                .reshape(-1, *self.actor_buffer[agent_id].masks.shape[2:]),
                available_actions,
                self.actor_buffer[agent_id]
                .active_masks[:-1]
                .reshape(-1, *self.actor_buffer[agent_id].active_masks.shape[2:]),
                self.critic_buffer.value_stds[:-1,:,agent_id].reshape(-1, 1),
            )

            # update factor for next agent
            factor = factor * _t2n(
                getattr(torch, self.action_aggregation)(
                    torch.exp(new_actions_logprob - old_actions_logprob), dim=-1
                ).reshape(
                    self.algo_args["train"]["episode_length"],
                    self.algo_args["train"]["n_rollout_threads"],
                    1,
                )
            )
            actor_train_infos.append(actor_train_info)
        
        # update critic
        critic_train_info = self.critic.train(self.critic_buffer, self.value_normalizer)
        
        # update graph actor
        # if self.state_type == "EP": # default, except for smac
        #     graph_actor_train_info = self.graph_actor.train(self.graph_actor_buffer, advantages.copy(), "EP")
        # elif self.state_type == "FP": # smac is FP
        #     graph_actor_train_info = self.graph_actor.train(self.graph_actor_buffer, advantages.copy(), "FP")
        
        return actor_train_infos, critic_train_info
