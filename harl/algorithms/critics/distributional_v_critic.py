"""V Critic."""
import torch
import torch.nn as nn
from harl.utils.models_tools import (
    get_grad_norm,
    huber_loss,
    mse_loss,
    update_linear_schedule,
)
from harl.utils.envs_tools import check
from harl.models.value_function_models.distv_net import Dist_V
from harl.models.base.mlp import MLPBase
from harl.utils.h_func import Fully_connected
import torch.distributions as TD
from harl.utils.distributional_utils import kl_variational_func, set_requires_grad
# from harl.utils.distributional_utils import q_log_prob
from torch.distributions import Normal
from copy import deepcopy

class DistVcritic:
    """Distributional V Critic.
    Critic that learns a distributional V-function.
    """

    def __init__(self, args, cent_obs_space, device=torch.device("cpu")):
        self.args = args
        self.device = device
        self.tpdv = dict(dtype=torch.float32, device=device)

        self.clip_param = args["clip_param"]
        self.critic_epoch = args["critic_epoch"]
        self.critic_num_mini_batch = args["critic_num_mini_batch"]
        self.data_chunk_length = args["data_chunk_length"]
        self.value_loss_coef = args["value_loss_coef"]
        self.functional_coef = args["functional_coef"]
        self.max_grad_norm = args["max_grad_norm"]
        self.huber_delta = args["huber_delta"]

        self.use_recurrent_policy = args["use_recurrent_policy"]
        self.use_naive_recurrent_policy = args["use_naive_recurrent_policy"]
        self.use_max_grad_norm = args["use_max_grad_norm"]
        self.use_clipped_value_loss = args["use_clipped_value_loss"]
        self.use_huber_loss = args["use_huber_loss"]
        self.use_policy_active_masks = args["use_policy_active_masks"]

        self.critic_lr = args["critic_lr"]
        self.hnet_lr = args["hnet_lr"]
        self.opti_eps = args["opti_eps"]
        self.weight_decay = args["weight_decay"]

        self.share_obs_space = cent_obs_space
        
        # td
        self.gamma = args["gamma"]
        
        self.critic = Dist_V(args, self.share_obs_space, self.device)
        
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=self.critic_lr,
            eps=self.opti_eps,
            weight_decay=self.weight_decay,
        )
        
        self.h_net = Fully_connected(args['h_net'], self.device)
        
        self.h_net_optimizer = torch.optim.Adam(
            self.h_net.parameters(),
            lr=self.hnet_lr,
            eps=self.opti_eps,
            weight_decay=self.weight_decay,
        )
        # self.dims = self.args['']
        # self.mu_gauss = TD.MultivariateNormal(torch.zeros(16000).to(self.device), torch.eye(16000).to(self.device)) # preset distribution
        self.mu_gauss = Normal(0, 1)
        self.inner_lr = args["inner_lr"]
        self.inner_iter = args["inner_iter"]
        self.jko_alpha = args["jko_alpha"]
    def lr_decay(self, episode, episodes):
        """Decay the actor and critic learning rates.
        Args:
            episode: (int) current training episode.
            episodes: (int) total number of training episodes.
        """
        update_linear_schedule(self.critic_optimizer, episode, episodes, self.critic_lr)

    def get_values(self, cent_obs, rnn_states_critic, masks, multi_sample = False):
        """Get value function predictions.
        Args:
            cent_obs: (np.ndarray) centralized input to the critic. (batch_size * num_agents, obs_dim)
            rnn_states_critic: (np.ndarray) if critic is RNN, RNN states for critic.
            masks: (np.ndarray) denotes points at which RNN states should be reset.
        Returns:
            values: (torch.Tensor) value function predictions.
            rnn_states_critic: (torch.Tensor) updated critic network RNN states.
        """
        
        # TODO: distributional value, add sample here
        if not multi_sample:
            sampled_V, value_mean, value_std, rnn_states_critic = self.critic(cent_obs, rnn_states_critic, masks)
        else:
            sampled_V, value_mean, value_std, rnn_states_critic = self.critic(cent_obs, rnn_states_critic, masks, multi_sample = True)
        return sampled_V, value_mean, value_std, rnn_states_critic
    


    def cal_JKO_loss(
        self, values, value_preds_batch, return_batch, value_normalizer=None
    ):
        """Calculate value function loss.
        Args:
            values: (torch.Tensor) value function predictions.
            value_preds_batch: (torch.Tensor) "old" value  predictions from data batch (used for value clip loss)
            return_batch: (torch.Tensor) reward to go returns.
            value_normalizer: (ValueNorm) normalize the rewards, denormalize critic outputs.
        Returns:
            value_loss: (torch.Tensor) value function loss.
        """
        value_pred_clipped = value_preds_batch + (values - value_preds_batch).clamp(
            -self.clip_param, self.clip_param
        )
        if value_normalizer is not None:
            value_normalizer.update(return_batch)
            error_clipped = (
                value_normalizer.normalize(return_batch) - value_pred_clipped
            )
            error_original = value_normalizer.normalize(return_batch) - values
        else:
            error_clipped = return_batch - value_pred_clipped
            error_original = return_batch - values

        if self.use_huber_loss:
            value_loss_clipped = huber_loss(error_clipped, self.huber_delta)
            value_loss_original = huber_loss(error_original, self.huber_delta)
        else:
            value_loss_clipped = mse_loss(error_clipped)
            value_loss_original = mse_loss(error_original)

        if self.use_clipped_value_loss:
            value_loss = torch.max(value_loss_original, value_loss_clipped)
        else:
            value_loss = value_loss_original

        value_loss = value_loss.mean()

        return value_loss
    
      
    
    def update(self, sample, value_normalizer=None):
        """Update critic network.
        Args:
            sample: (Tuple) contains data batch with which to update networks.
            value_normalizer: (ValueNorm) normalize the rewards, denormalize critic outputs.
        Returns:
            value_loss: (torch.Tensor) value function loss.
            critic_grad_norm: (torch.Tensor) gradient norm from critic update.
        """
        (
            share_obs_batch,
            rnn_states_critic_batch,
            value_preds_batch,
            return_batch,
            masks_batch,
            reward_batch,
            next_share_obs_batch
        ) = sample

        value_preds_batch = check(value_preds_batch).to(**self.tpdv)
        return_batch = check(return_batch).to(**self.tpdv)
        reward_batch = check(reward_batch).to(**self.tpdv)
        next_share_obs_batch = check(next_share_obs_batch).to(**self.tpdv)
        
        
        with torch.no_grad():
            # gradient of Z_k
            _, old_mean, old_std, _ = self.get_values(
                share_obs_batch, rnn_states_critic_batch, masks_batch
            )
        temp_critic = deepcopy(self.critic)
        inner_optimizer = torch.optim.Adam(temp_critic.parameters(), lr=self.inner_lr)
        for i in range(self.inner_iter):
            inner_optimizer.zero_grad()
            values, temp_mean, temp_std, _ = temp_critic(
                share_obs_batch, rnn_states_critic_batch, masks_batch
            )
            wasserstein_loss = ((temp_mean - old_mean)**2 + (temp_std - old_std)**2).mean()
            jko_term1 = (1 / (2 * self.jko_alpha)) * wasserstein_loss

            # values, _, _, _ = self.get_values(
            #     share_obs_batch, rnn_states_critic_batch, masks_batch, multi_sample=True
            # )
            
            
            # next_values, next_mean, next_std, _ = self.get_values(
            #         next_share_obs_batch, rnn_states_critic_batch, masks_batch, multi_sample=False
            # )
            
            
            
            # kl dual update (maximize)
            # for j in range(0, self.args['kl_epoch']):
            #     now_values, _, _, _ = self.get_values(
            #         share_obs_batch, rnn_states_critic_batch, masks_batch, multi_sample=False
            # )
            #     next_values, next_mean, next_std, _ = self.get_values(
            #         next_share_obs_batch, rnn_states_critic_batch, masks_batch, multi_sample=False
            # )
                
            #     target_dist = Normal(next_mean.squeeze(-1), next_std.squeeze(-1)) # preset
            #     self.h_net_optimizer.zero_grad()
            #     kl_loss = -kl_variational_func(now_values.squeeze(-1), self.mu_gauss, self.h_net, target_dist)
            #     kl_loss.backward()
            #     if self.use_max_grad_norm:
            #         nn.utils.clip_grad_norm_(
            #             self.h_net.parameters(), self.max_grad_norm
            #         )
            #     self.h_net_optimizer.step()
            
            # # primal update (minimize)
            # set_requires_grad(self.h_net, False)    
            # _, next_mean, next_std, _ = self.get_values(
            #     next_share_obs_batch, rnn_states_critic_batch, masks_batch, multi_sample=True
            # )
            # target_dist_for_critic = Normal(next_mean.squeeze(-1), next_std.squeeze(-1))    
            
            # jko_term2 = kl_variational_func(values.squeeze(-1).mean(dim=0), self.mu_gauss, self.h_net, target_dist_for_critic)
            
            jko_term2 = self.cal_JKO_loss(values, value_preds_batch, return_batch, value_normalizer=value_normalizer)
            
            value_loss = jko_term1 + self.functional_coef * jko_term2
                    
        


            inner_optimizer.zero_grad()

            (value_loss * self.value_loss_coef).backward()
            
        # value_loss = self.cal_JKO_loss(
        #         values, value_preds_batch, return_batch, value_normalizer=value_normalizer
        # )

            if self.use_max_grad_norm:
                critic_grad_norm = nn.utils.clip_grad_norm_(
                    temp_critic.parameters(), self.max_grad_norm
                )
            else:
                critic_grad_norm = get_grad_norm(temp_critic.parameters())

            inner_optimizer.step()
        
        self.critic.load_state_dict(temp_critic.state_dict())
        if self.use_max_grad_norm:
            critic_grad_norm = nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.max_grad_norm
            )
        else:
            critic_grad_norm = get_grad_norm(self.critic.parameters())
        
        return value_loss, critic_grad_norm

    def train(self, critic_buffer, value_normalizer=None):
        """Perform a training update using minibatch GD.
        Args:
            critic_buffer: (OnPolicyCriticBufferEP or OnPolicyCriticBufferFP) buffer containing training data related to critic.
            value_normalizer: (ValueNorm) normalize the rewards, denormalize critic outputs.
        Returns:
            train_info: (dict) contains information regarding training update (e.g. loss, grad norms, etc).
        """

        train_info = {}

        train_info["value_loss"] = 0
        train_info["critic_grad_norm"] = 0

        for _ in range(self.critic_epoch):
            if self.use_recurrent_policy:
                data_generator = critic_buffer.recurrent_generator_critic(
                    self.critic_num_mini_batch, self.data_chunk_length
                )
            elif self.use_naive_recurrent_policy:
                data_generator = critic_buffer.naive_recurrent_generator_critic(
                    self.critic_num_mini_batch
                )
            else:
                data_generator = critic_buffer.feed_forward_generator_critic(
                    self.critic_num_mini_batch
                )

            for sample in data_generator:
                value_loss, critic_grad_norm = self.update(
                    sample, value_normalizer=value_normalizer
                )

                train_info["value_loss"] += value_loss.item()
                train_info["critic_grad_norm"] += critic_grad_norm

        num_updates = self.critic_epoch * self.critic_num_mini_batch

        for k, _ in train_info.items():
            train_info[k] /= num_updates
            
        return train_info

    def prep_training(self):
        """Prepare for training."""
        self.critic.train()

    def prep_rollout(self):
        """Prepare for rollout."""
        self.critic.eval()


