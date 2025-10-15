import torch
import torch.nn as nn
from harl.models.base.cnn import CNNBase
from harl.models.base.mlp import MLPBase
from harl.models.base.rnn import RNNLayer
from harl.utils.envs_tools import check, get_shape_from_obs_space
from harl.utils.models_tools import init, get_init_method
from torch.distributions import Normal


class Dist_V(nn.Module):
    """Distribtutional V Network. Outputs value function predictions given global states."""

    def __init__(self, args, cent_obs_space, device=torch.device("cpu")):
        """Initialize VNet model.
        Args:
            args: (dict) arguments containing relevant model information.
            cent_obs_space: (gym.Space) centralized observation space.
            device: (torch.device) specifies the device to run on (cpu/gpu).
        """
        super(Dist_V, self).__init__()
        self.hidden_sizes = args["hidden_sizes"]
        self.initialization_method = args["initialization_method"]
        self.use_naive_recurrent_policy = args["use_naive_recurrent_policy"]
        self.use_recurrent_policy = args["use_recurrent_policy"]
        self.recurrent_n = args["recurrent_n"]
        self.tpdv = dict(dtype=torch.float32, device=device)
        init_method = get_init_method(self.initialization_method)

        cent_obs_shape = get_shape_from_obs_space(cent_obs_space)
        base = CNNBase if len(cent_obs_shape) == 3 else MLPBase
        self.base = base(args, cent_obs_shape)
        
        self.sampling_step = args["sampling_step"]
        self.use_diff = args["use_diff"]
        self.diff_delta = args["diff_delta"]
        self.use_quantile = args["use_quantile"]
        self.quant = args["quant"]
        
        self.std_eps = args["std_eps"]

        if self.use_naive_recurrent_policy or self.use_recurrent_policy:
            self.rnn = RNNLayer(
                self.hidden_sizes[-1],
                self.hidden_sizes[-1],
                self.recurrent_n,
                self.initialization_method,
            )

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0))

        self.v_out = init_(nn.Linear(self.hidden_sizes[-1], 2)) # mean and std

        self.to(device)

    def forward(self, cent_obs, rnn_states, masks, multi_sample = False):
        """Compute actions from the given inputs.
        Args:
            cent_obs: (np.ndarray / torch.Tensor) observation inputs into network.
            rnn_states: (np.ndarray / torch.Tensor) if RNN network, hidden states for RNN.
            masks: (np.ndarray / torch.Tensor) mask tensor denoting if RNN states should be reinitialized to zeros.
        Returns:
            values: (torch.Tensor) value function predictions.
            rnn_states: (torch.Tensor) updated RNN hidden states.
        """
        cent_obs = check(cent_obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        critic_features = self.base(cent_obs)
        if self.use_naive_recurrent_policy or self.use_recurrent_policy:
            critic_features, rnn_states = self.rnn(critic_features, rnn_states, masks)
        logits = self.v_out(critic_features)
        
        
        value_mean, value_std = torch.chunk(logits, chunks=2, dim=-1)
        
        value_std = nn.functional.softplus(value_std)
                
        StochaV = torch.cat((value_mean, value_std), dim=-1)
        
        sampled_V = self.ReparaV(StochaV, multi_sample=multi_sample)
                
        return sampled_V, value_mean, value_std, rnn_states

    def ReparaV(self, StochaV, multi_sample = False):
        mean, std = StochaV[..., 0], StochaV[..., -1] # (num_agents * n_rollout_threads * episode_length)
        # std = log_std.exp()

        normal = Normal(torch.zeros_like(mean), torch.ones_like(std))
        eps = normal.sample((self.sampling_step,))  
        eps = torch.clamp(eps, -self.std_eps, self.std_eps)
        sampled_Z = mean + torch.mul(eps , std)  # (self.sampling_step, num_agents * n_rollout_threads * episode_length)
        
        # constrain the scale
        # max_val, _ = sampled_Z.max(dim=0)  
        # min_val, _ = sampled_Z.min(dim=0)
        # abs_diff = (max_val - min_val).abs() 
        
        # if self.use_diff: 

        #     abs_diff = (max_val - min_val).abs() 
        #     mean_Z = sampled_Z.mean(dim=0)     
        #     Z = mean_Z - self.diff_delta * abs_diff
            # Z_value = sampled_Z.unsqueeze(-1)
        # get high performance in manyagent_swimmer, below is not needed
        # elif self.use_quantile:
        #     Z = torch.quantile(sampled_Z, q=self.quant, dim=0)
        # else:
        #     q1 = torch.quantile(sampled_Z, 0.25, dim=0)
        #     q3 = torch.quantile(sampled_Z, 0.75, dim=0)
        #     mask = (sampled_Z >= q1.unsqueeze(0)) & (sampled_Z <= q3.unsqueeze(0))
        #     sum_Z = (sampled_Z * mask).sum(dim=0)
        #     count_Z = mask.sum(dim=0)
        #     Z = sum_Z / count_Z
        if not multi_sample:
            return sampled_Z.mean(dim=0).unsqueeze(-1)
        else:
            return sampled_Z.unsqueeze(-1)