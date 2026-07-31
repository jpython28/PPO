import torch
import sys
import pyqtgraph as pg
import gymnasium as gym
from yaml import safe_load
from model import DiscreteModel
from collections import deque
from PyQt6.QtWidgets import QApplication
from time import perf_counter

with open("config.yaml", "r") as f:
    config = safe_load(f)

env_name = config["env_name"]
discount = config["discount"]
gae_coefficient = config["gae_coefficient"]
clip_range = config["clip_range"]
value_loss_weight = config["value_loss_weight"]
entropy_weight = config["entropy_weight"]
num_steps = config["num_steps"]
actor_start_lr = config["actor_start_lr"]
actor_end_lr = config["actor_end_lr"]
actor_lr_decay_steps = config["actor_lr_decay_steps"]
critic_start_lr = config["critic_start_lr"]
critic_end_lr = config["critic_end_lr"]
critic_lr_decay_steps = config["critic_lr_decay_steps"]
batch_envs = config["batch_envs"]
batch_steps_per_env = config["batch_steps_per_env"]
epochs_per_batch = config["epochs_per_batch"]
minibatch_size = config["minibatch_size"]
eval_episodes = config["eval_episodes"]

model = DiscreteModel(config["model"])

actor_optim = torch.optim.Adam(model.actor.parameters(), lr=actor_start_lr, eps=1e-5)
critic_optim = torch.optim.Adam(model.critic.parameters(), lr=critic_start_lr, eps=1e-5)


app = QApplication(sys.argv)
win = pg.GraphicsLayoutWidget(show=True, title=f"PPO: {env_name}")
episodic_return_plot = win.addPlot(title="Episodic Return")
episodic_return_curve = episodic_return_plot.plot()
episode_len_plot = win.addPlot(title="Episode Length")
episode_len_curve = episode_len_plot.plot()
sps_plot = win.addPlot(title="Steps per Second")
sps_curve = sps_plot.plot()
kl_plot = win.addPlot(title="Approximate KL")
kl_curve = kl_plot.plot()
win.nextRow()
clip_frac_plot = win.addPlot(title="Clip Fraction")
clip_frac_curve = clip_frac_plot.plot()
mean_prob_ratio_plot = win.addPlot(title="Mean Probability Ratio")
mean_prob_ratio_curve = mean_prob_ratio_plot.plot()
max_prob_ratio_plot = win.addPlot(title="Max Probability Ratio")
max_prob_ratio_curve = max_prob_ratio_plot.plot()
explained_variance_plot = win.addPlot(title="Explained Variance")
explained_variance_curve = explained_variance_plot.plot()
win.nextRow()
entropy_plot = win.addPlot(title="Entropy")
entropy_curve = entropy_plot.plot()

def update_plots(steps, returns, lengths, steps_per_secs, kl, clip_fracs, mean_prob_ratios, max_prob_ratios, explained_variances, entropies):
    episodic_return_curve.setData(steps, returns)
    episode_len_curve.setData(steps, lengths)
    sps_curve.setData(steps, steps_per_secs)
    kl_curve.setData(steps, kl)
    clip_frac_curve.setData(steps, clip_fracs)
    mean_prob_ratio_curve.setData(steps, mean_prob_ratios)
    max_prob_ratio_curve.setData(steps, max_prob_ratios)
    explained_variance_curve.setData(steps, explained_variances)
    entropy_curve.setData(steps, entropies)

def eval_model(episodes: int):
    eval_env = gym.make(env_name)
    total_reward = 0.0
    total_length = 0.0
    for _ in range(episodes):
        episode_length = 0
        terminated, truncated = False, False
        obs, _ = eval_env.reset()
        while not (terminated or truncated):
            action = torch.argmax(model(torch.tensor(obs)))
            obs, reward, terminated, truncated, _ = eval_env.step(action.numpy())
            total_reward += float(reward)
            episode_length += 1
        total_length += episode_length
    return total_reward/episodes, total_length/episodes
            
returns = []
lengths = []
steps_per_secs = []
steps = []
kl = []
clip_fracs = []
mean_prob_ratios = []
max_prob_ratios = []
explained_variances = []
entropies = []
total_steps = 0
while total_steps < num_steps:
    batch = model.get_batch(env_name, batch_envs, batch_steps_per_env, discount, gae_coefficient)
    start_time = perf_counter()
    time_start_steps = total_steps
    batch_kl = []
    batch_clip_fracs = []
    batch_mean_prob_ratios = []
    batch_max_prob_ratios = []
    batch_explained_variances = []
    batch_entropies = []
    for epoch in range(epochs_per_batch):
        print(f"Epoch {epoch+1}/{epochs_per_batch}, Steps {total_steps}/{num_steps}")
        for i, minibatch in enumerate(torch.utils.data.DataLoader(batch, minibatch_size, shuffle=True)):
            obs, reward, terminated, truncated, probs, action, next_obs, value, advantage, norm_advantage = minibatch
            actor_optim.zero_grad()
            critic_optim.zero_grad()
            new_probs = model.actor(obs)
            v_target = advantage + value
            entropy = -torch.sum(new_probs*torch.log(new_probs), dim=-1)
            batch_entropies.append(entropy.mean().detach().numpy())
            new_log_prob = torch.log(new_probs[:, action])
            old_log_prob = torch.log(probs[:, action])
            prob_ratio = torch.exp(new_log_prob-old_log_prob)
            batch_kl.append(((prob_ratio-1)-torch.log(prob_ratio)).mean().detach().numpy())
            batch_clip_fracs.append((torch.gt(torch.abs(prob_ratio-1), clip_range)).float().mean().detach().numpy())
            batch_mean_prob_ratios.append(prob_ratio.mean().detach().numpy())
            batch_max_prob_ratios.append(prob_ratio.max().detach().numpy())
            surrogate = torch.mean(torch.min(prob_ratio*norm_advantage, torch.clip(prob_ratio, 1-clip_range, 1+clip_range)*advantage))
            value_loss = torch.pow(model.critic(obs)-v_target, 2)
            batch_explained_variances.append((1-torch.var(v_target-model.critic(obs))/torch.var(v_target)).detach().numpy())
            loss = torch.mean(-surrogate+value_loss_weight*value_loss-entropy_weight*entropy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 0.5)
            torch.nn.utils.clip_grad_norm_(model.critic.parameters(), 0.5)
            actor_optim.step()
            critic_optim.step()
            total_steps += 1
            app.processEvents()
        if total_steps >= num_steps:
            break
    episodic_return, episode_length = eval_model(eval_episodes)
    steps.append(total_steps)
    returns.append(episodic_return)
    steps_per_secs.append((total_steps-time_start_steps)/(perf_counter()-start_time))
    lengths.append(episode_length)
    kl.append(sum(batch_kl)/len(batch_kl))
    clip_fracs.append(sum(batch_clip_fracs)/len(batch_clip_fracs))
    mean_prob_ratios.append(sum(batch_mean_prob_ratios)/len(batch_mean_prob_ratios))
    max_prob_ratios.append(max(batch_max_prob_ratios))
    explained_variances.append(sum(batch_explained_variances)/len(batch_explained_variances))
    entropies.append(sum(batch_entropies)/len(batch_entropies))
    update_plots(steps, returns, lengths, steps_per_secs, kl, clip_fracs, mean_prob_ratios, max_prob_ratios, explained_variances, entropies)

with torch.inference_mode():
    env = gym.make(env_name, render_mode="human")
    obs, _ = env.reset()
    while True:
        action = torch.argmax(model(torch.tensor(obs)))
        obs, reward, terminated, truncated, _ = env.step(action.numpy())
        env.render()
        if terminated or truncated:
            obs, _ = env.reset()