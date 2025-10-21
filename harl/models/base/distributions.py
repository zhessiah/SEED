"""Modify standard PyTorch distributions so they to make compatible with this codebase."""
import torch
import torch.nn as nn
from harl.utils.models_tools import init, get_init_method
import torch.nn.functional as F

class FixedCategorical(torch.distributions.Categorical):
    """Modify standard PyTorch Categorical."""

    def sample(self):
        return super().sample().unsqueeze(-1)
    
    def reverse_sample(self):
        reverse_probs = self.probs + 1e-8

        # Calculate the reciprocal of the probabilities
        reciprocal_probs = 1.0 / reverse_probs

        # Set the reciprocal of zero probabilities to zero
        reciprocal_probs[self.probs == 0] = 0

        # Normalize the reciprocal probabilities so they sum to 1
        reciprocal_probs = reciprocal_probs / reciprocal_probs.sum()

        # Create a new Categorical distribution with the reciprocal probabilities
        dist = torch.distributions.Categorical(reciprocal_probs)

        # Sample from the new distribution
        return dist.sample().unsqueeze(-1)

    def log_probs(self, actions):
        return (
            super()
            .log_prob(actions.squeeze(-1))
            .view(actions.size(0), -1)
            .sum(-1)
            .unsqueeze(-1)
        )

    def mode(self):
        return self.probs.argmax(dim=-1, keepdim=True)

    def argmin(self):
        return self.probs.argmin(dim=-1, keepdim=True)

class FixedNormal(torch.distributions.Normal):
    """Modify standard PyTorch Normal."""

    def log_probs(self, actions):
        return super().log_prob(actions)

    def entropy(self):
        return super().entropy().sum(-1)

    def mode(self):
        return self.mean
    
    def argmin(self):
        return self.mean + self.variance
    
    def reverse_sample(self):
        # Transform the mean and variance
        new_mean = self.mean + 1.0
        new_variance = 1.0 / (self.variance + 1e-8)

        # Create a new Normal distribution with the transformed parameters
        dist = torch.distributions.Normal(new_mean, new_variance)

        # Sample from the new distribution
        return dist.sample()


class Categorical(nn.Module):
    """A linear layer followed by a Categorical distribution."""

    def __init__(
        self, num_inputs, num_outputs, initialization_method="orthogonal_", gain=0.01
    ):
        super(Categorical, self).__init__()
        init_method = get_init_method(initialization_method)

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain)

        self.linear = init_(nn.Linear(num_inputs, num_outputs))

    def forward(self, x, available_actions=None):
        x = self.linear(x)
        if available_actions is not None:
            x[available_actions == 0] = -1e10
        return FixedCategorical(logits=x)


class DiagGaussian(nn.Module):
    """A linear layer followed by a Diagonal Gaussian distribution."""

    def __init__(
        self,
        num_inputs,
        num_outputs,
        initialization_method="orthogonal_",
        gain=0.01,
        args=None,
    ):
        super(DiagGaussian, self).__init__()

        init_method = get_init_method(initialization_method)

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain)

        if args is not None:
            self.std_x_coef = args["std_x_coef"]
            self.std_y_coef = args["std_y_coef"]
        else:
            self.std_x_coef = 1.0
            self.std_y_coef = 0.5
        self.fc_mean = init_(nn.Linear(num_inputs, num_outputs))
        log_std = torch.ones(num_outputs) * self.std_x_coef
        self.log_std = torch.nn.Parameter(log_std)

    def forward(self, x, available_actions=None):
        action_mean = self.fc_mean(x)
        action_std = torch.sigmoid(self.log_std / self.std_x_coef) * self.std_y_coef
        return FixedNormal(action_mean, action_std)


class DiagGaussian_exp(nn.Module):
    """A linear layer followed by a Diagonal Gaussian distribution."""

    def __init__(
        self,
        num_inputs,
        num_outputs,
        initialization_method="orthogonal_",
        gain=0.01,
        args=None,
    ):
        super(DiagGaussian_exp, self).__init__()

        init_method = get_init_method(initialization_method)

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain)

        # if args is not None:
        #     self.std_x_coef = args["std_x_coef"]
        #     self.std_y_coef = args["std_y_coef"]
        # else:
        #     self.std_x_coef = 1.0
        #     self.std_y_coef = 0.5
        self.fc_mean = init_(nn.Linear(num_inputs, num_outputs))
        self.log_std = init_(nn.Linear(num_inputs, num_outputs))
        # 用于扩展 std 维度的线性层
        self.std_expand = init_(nn.Linear(1, num_inputs))

    def forward(self, x, std, available_actions=None):
        action_mean = self.fc_mean(x)
        std_expanded = self.std_expand(std)
        action_std = torch.sigmoid(F.softplus(self.log_std(std_expanded))) * 0.5 + 1e-5
        return FixedNormal(action_mean, action_std)