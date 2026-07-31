import torch
import gymnasium as gym
import numpy as np
from torch import nn
from math import sqrt
from data import Batch
from tensordict import TensorClass

def normalize_obs(obs: np.ndarray):
    return np.clip((obs-obs.mean())/(obs.std()+1e-8), -10, 10)

def init_linear(linear: nn.Module, gain=sqrt(2)):
    if isinstance(linear, nn.Linear):
        nn.init.orthogonal_(linear.weight, gain)
        if linear.bias is not None:
            nn.init.constant_(linear.bias, 0.0)

class ReLUFeedforward(nn.Sequential):
    def __init__(self, num_inputs: int, num_outputs: int, *hidden_layers: int, final_layer_gain: float):
        super().__init__()
        self.append(nn.Linear(num_inputs, hidden_layers[0]))
        self.append(nn.ReLU())
        for i in range(len(hidden_layers)-1):
            self.append(nn.Linear(hidden_layers[i], hidden_layers[i+1]))
            self.append(nn.ReLU())
        self.apply(init_linear)
        final_layer = nn.Linear(hidden_layers[-1], num_outputs)
        init_linear(final_layer, final_layer_gain)
        self.append(final_layer)

class Actor(nn.Module):
        def __init__(self, num_observations: int, num_actions: int, *hidden_layers: int):
            super().__init__()
            self.feedforward = ReLUFeedforward(num_observations, num_actions, *hidden_layers, final_layer_gain=0.01)
            self.feedforward.append(nn.Softmax(dim=-1))
        def forward(self, x: torch.Tensor):
            return self.feedforward(x)

class Critic(nn.Module):
        def __init__(self, num_observations: int, *hidden_layers: int):
            super().__init__()
            self.feedforward = ReLUFeedforward(num_observations, 1, *hidden_layers, final_layer_gain=1.0)
        def forward(self, x: torch.Tensor):
                    return self.feedforward(x)

class DiscreteModel:
    def __init__(self, config: dict):
        self.num_observations = config["num_observations"]
        self.num_actions = config["num_actions"]
        self.actor = Actor(self.num_observations, self.num_actions, *config["policy_hidden_layers"])
        self.critic = Critic(self.num_observations, *config["critic_hidden_layers"])

    def __call__(self, x: torch.Tensor):
        return self.actor(x)

    def get_batch(self, env_name: str, num_envs: int, num_steps: int, discount: float, gae_coefficient: float):
        env = gym.make_vec(id=env_name, num_envs=num_envs)
        next_obs, info = env.reset()
        next_obs = normalize_obs(next_obs)
        obs_arr = list([[] for _ in range(num_envs)])
        reward_arr =  list([[] for _ in range(num_envs)])
        terminated_arr =  list([[] for _ in range(num_envs)])
        truncated_arr =  list([[] for _ in range(num_envs)])
        probs_arr =  list([[] for _ in range(num_envs)])
        action_arr =  list([[] for _ in range(num_envs)])
        next_obs_arr =  list([[] for _ in range(num_envs)])
        value_arr =  list([[] for _ in range(num_envs)])
        advantage_arr =  list([[] for _ in range(num_envs)])
        for _ in range(num_steps):
            obs = next_obs
            with torch.inference_mode():
                probs = self.actor(torch.tensor(obs))
                value = self.critic(torch.tensor(obs)).numpy().squeeze()
                action = torch.multinomial(probs, 1)[:, 0]
                next_obs, reward, terminated, truncated, info = env.step(action.detach().numpy())
            next_obs = normalize_obs(next_obs)
            saved_next_obs = next_obs
            if "final_observation" in info.keys():
                saved_next_obs[truncated, :] = np.array(info["final_observation"])[truncated]
            for i in range(num_envs):
                obs_arr[i].append(obs[i])
                reward_arr[i].append(reward[i])
                terminated_arr[i].append(terminated[i])
                truncated_arr[i].append(truncated[i])
                probs_arr[i].append(probs[i])
                action_arr[i].append(action[i])
                next_obs_arr[i].append(saved_next_obs[i])
                value_arr[i].append(value[i])
                advantage_arr[i].append(np.array(0))

        obs_arr = np.concatenate(obs_arr)
        reward_arr = np.concatenate(reward_arr)
        terminated_arr = np.concatenate(terminated_arr)
        truncated_arr = np.concatenate(truncated_arr)
        probs_arr = np.concatenate(probs_arr)
        action_arr = np.concatenate(action_arr)
        next_obs_arr = np.concatenate(next_obs_arr)
        value_arr = np.concatenate(value_arr)
        advantage_arr = np.concatenate(advantage_arr)

        gae = 0
        for i in range(len(obs_arr)-1, -1, -1):
            done_mask = 1-(np.logical_or(terminated_arr[i], truncated_arr[i])).astype(np.uint8)
            delta = reward_arr[i] + discount * self.critic(torch.tensor(next_obs_arr[i])) * done_mask - self.critic(torch.tensor(obs_arr[i]))
            gae = delta + discount * gae_coefficient * done_mask * gae
            advantage_arr[i] = gae
        batch = Batch(obs_arr, reward_arr, terminated_arr, truncated_arr, probs_arr, action_arr, next_obs_arr, value_arr, advantage_arr)
        return batch