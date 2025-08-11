import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random

class PreferenceNetwork(nn.Module):
    """Neural network for learning preferences between trajectory pairs"""
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(PreferenceNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.network(x)

class PbRLAgent:
    """Preference-based Reinforcement Learning Agent"""
    
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        
        # Networks
        self.actor = PreferenceNetwork(state_dim, action_dim)
        self.critic = PreferenceNetwork(state_dim, action_dim)
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)
        
        # Experience buffer
        self.trajectory_buffer = deque(maxlen=1000)
        self.preference_buffer = deque(maxlen=1000)
        
        # Exploration parameters
        self.epsilon = 0.1
        
    def get_action(self, state_obs, training=True, action_space=None):
        """Get action using epsilon-greedy policy. Expects state_obs as a flat array. Returns float32 array of correct shape."""
        if training and random.random() < self.epsilon:
            if action_space is not None:
                action = action_space.sample()
            else:
                action = np.random.uniform(-1, 1, self.action_dim)
            return np.asarray(action, dtype=np.float32)
        
        state_tensor = torch.FloatTensor(state_obs).unsqueeze(0)
        with torch.no_grad():
            action = self.actor(state_tensor, torch.zeros(1, self.action_dim))
            action = torch.tanh(action)
        action_np = action.squeeze().cpu().numpy()
        # Clip to action space if provided
        if action_space is not None:
            action_np = np.clip(action_np, action_space.low, action_space.high)
        return action_np.astype(np.float32)
    
    def collect_trajectory(self, env, max_steps=100):
        """Collect a single trajectory. Uses only the 'observation' part of the state for agent input."""
        trajectory = []
        state, _ = env.reset()
        state_obs = state['observation']
        action_space = env.action_space
        
        for step in range(max_steps):
            action = self.get_action(state_obs, action_space=action_space)
            next_state, reward, terminated, truncated, info = env.step(action)
            next_state_obs = next_state['observation']
            
            trajectory.append({
                'state': state_obs,
                'action': action,
                'reward': reward,
                'next_state': next_state_obs,
                'terminated': terminated
            })
            
            state_obs = next_state_obs
            if terminated or truncated:
                break
        
        return trajectory
    
    def add_trajectory(self, trajectory):
        """Add trajectory to buffer"""
        self.trajectory_buffer.append(trajectory)
    
    def add_preference(self, trajectory_a, trajectory_b, preference):
        """
        Add preference feedback
        preference: 0 if trajectory_a is preferred, 1 if trajectory_b is preferred
        """
        self.preference_buffer.append({
            'trajectory_a': trajectory_a,
            'trajectory_b': trajectory_b,
            'preference': preference
        })
    
    def compute_trajectory_reward(self, trajectory):
        """Compute cumulative reward for a trajectory"""
        return sum(step['reward'] for step in trajectory)
    
    def train_preference_network(self, batch_size=32):
        """Train the preference network on collected preferences"""
        if len(self.preference_buffer) < batch_size:
            return
        
        batch = random.sample(self.preference_buffer, batch_size)
        
        for preference_data in batch:
            traj_a = preference_data['trajectory_a']
            traj_b = preference_data['trajectory_b']
            preference = preference_data['preference']
            
            # Compute preference scores
            score_a = self.compute_trajectory_reward(traj_a)
            score_b = self.compute_trajectory_reward(traj_b)
            
            # Convert to probability
            prob_a = torch.sigmoid(torch.tensor(score_a - score_b))
            target_prob = torch.tensor(1.0 - preference, dtype=torch.float32)
            
            # Compute loss
            loss = nn.BCELoss()(prob_a, target_prob)
            
            # Update networks
            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            loss.backward()
            self.actor_optimizer.step()
            self.critic_optimizer.step()
    
    def update_epsilon(self, decay_rate=0.995):
        """Decay exploration rate"""
        self.epsilon *= decay_rate
        self.epsilon = max(self.epsilon, 0.01) 