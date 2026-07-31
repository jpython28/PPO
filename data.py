import torch
import numpy as np

class Batch(torch.utils.data.Dataset):
    def __init__(self, obs, reward, terminated, truncated, probs, action, next_obs, value, advantage):
        super().__init__()
        self.transitions = [obs, reward, terminated, truncated, probs, action, next_obs, value, advantage]
        self.transitions.append((self.transitions[-1]-self.transitions[-1].mean())/(self.transitions[-1].std() + 1e-8))
    def __getitem__(self, index):
        return tuple([torch.tensor(i[index]) for i in self.transitions])
    def __len__(self):
        return len(self.transitions[0])