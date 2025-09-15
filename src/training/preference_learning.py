import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import seaborn as sns
import torch.nn.functional as F

class PreferenceLearner:
    """Learns reward function from human preferences"""
    
    def __init__(self, state_dim, action_dim, learning_rate=1e-3):
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Reward network
        self.reward_network = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
        
        self.optimizer = optim.Adam(self.reward_network.parameters(), lr=learning_rate)
        self.criterion = nn.BCELoss()
        
        # Preference data
        self.preferences = []
        self.trajectory_pairs = []
        
    def extract_features(self, trajectory):
        """Extract features from trajectory for reward learning. Uses only flat observation arrays."""
        features = []
        
        for step in trajectory:
            # Concatenate state_obs and action
            feature = np.concatenate([step['state'], step['action']])
            features.append(feature)
        
        return np.array(features)
    
    def compute_trajectory_reward(self, trajectory, require_grad=False):
        """Compute total reward for a trajectory using learned reward function. Returns tensor if require_grad else float."""
        features = self.extract_features(trajectory)
        rewards = []
        for feature in features:
            feature_tensor = torch.FloatTensor(feature).unsqueeze(0)
            if require_grad:
                reward = self.reward_network(feature_tensor)
            else:
                with torch.no_grad():
                    reward = self.reward_network(feature_tensor)
            rewards.append(reward)
        if len(rewards) == 0:
            return torch.tensor(0.0, requires_grad=require_grad) if require_grad else 0.0
        rewards = torch.cat(rewards)
        return rewards.sum() if require_grad else rewards.sum().item()
    
    def add_preference(self, trajectory_a, trajectory_b, preference):
        """
        Add a preference pair
        preference: 0 if trajectory_a is preferred, 1 if trajectory_b is preferred
        """
        self.trajectory_pairs.append((trajectory_a, trajectory_b))
        self.preferences.append(preference)
    
    def train_reward_network(self, epochs=100, batch_size=32):
        """Train the reward network on collected preferences"""
        if len(self.preferences) < 2:
            return
        
        for epoch in range(epochs):
            total_loss = 0
            
            # Sample batch of preferences
            indices = np.random.choice(len(self.preferences), 
                                     min(batch_size, len(self.preferences)), 
                                     replace=False)
            
            for idx in indices:
                traj_a, traj_b = self.trajectory_pairs[idx]
                preference = self.preferences[idx]
                
                # Compute rewards (with gradients)
                reward_a = self.compute_trajectory_reward(traj_a, require_grad=True)
                reward_b = self.compute_trajectory_reward(traj_b, require_grad=True)
                
                # Convert to probability
                logit = reward_a - reward_b
                prob_a = torch.sigmoid(logit)
                target_prob = torch.tensor(1.0 - preference, dtype=torch.float32)
                
                # Compute loss
                loss = self.criterion(prob_a, target_prob)
                total_loss += loss.item()
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
            
            if epoch % 20 == 0:
                print(f"Epoch {epoch}, Loss: {total_loss/len(indices):.4f}")
    
    def get_trajectory_score(self, trajectory):
        """Get a single score for a trajectory"""
        return self.compute_trajectory_reward(trajectory)
    
    def compare_trajectories(self, trajectory_a, trajectory_b):
        """Compare two trajectories and return preference probability"""
        reward_a = self.compute_trajectory_reward(trajectory_a)
        reward_b = self.compute_trajectory_reward(trajectory_b)
        
        logit = reward_a - reward_b
        prob_a_preferred = torch.sigmoid(torch.tensor(logit)).item()
        
        return prob_a_preferred
    
    def visualize_preferences(self):
        """Visualize the learned preferences"""
        if len(self.preferences) < 2:
            print("Not enough preference data to visualize")
            return
        
        # Plot preference distribution
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 3, 1)
        plt.hist(self.preferences, bins=[0, 1, 2], align='left', rwidth=0.8)
        plt.title('Preference Distribution')
        plt.xlabel('Preference (0: A, 1: B)')
        plt.ylabel('Count')
        
        # Plot trajectory lengths
        lengths_a = [len(traj_a) for traj_a, _ in self.trajectory_pairs]
        lengths_b = [len(traj_b) for _, traj_b in self.trajectory_pairs]
        
        plt.subplot(1, 3, 2)
        plt.scatter(lengths_a, lengths_b, c=self.preferences, cmap='viridis')
        plt.xlabel('Trajectory A Length')
        plt.ylabel('Trajectory B Length')
        plt.title('Trajectory Lengths vs Preference')
        plt.colorbar(label='Preference')
        
        # Plot reward differences
        reward_diffs = []
        for traj_a, traj_b in self.trajectory_pairs:
            reward_a = sum(step['reward'] for step in traj_a)
            reward_b = sum(step['reward'] for step in traj_b)
            reward_diffs.append(reward_a - reward_b)
        
        plt.subplot(1, 3, 3)
        plt.hist(reward_diffs, bins=20, alpha=0.7)
        plt.axvline(x=0, color='red', linestyle='--', label='Equal rewards')
        plt.xlabel('Reward Difference (A - B)')
        plt.ylabel('Count')
        plt.title('Reward Differences')
        plt.legend()
        
        plt.tight_layout()
        plt.show()

class SyntheticPreferenceOracle:
    """
    Synthetic oracle that provides preferences based on a hidden linear combination of trajectory features.
    Features: [total_reward, -length, -mean_action_magnitude, -mean_gripper_obj_dist]
    The weights are fixed (random by default, or user-provided).
    """
    def __init__(self, noise_level=0.1, weights=None):
        self.noise_level = noise_level
        if weights is not None:
            self.weights = np.array(weights, dtype=np.float32)
        else:
            self.weights = np.random.randn(4).astype(np.float32)

    @staticmethod
    def extract_features(trajectory):
        total_reward = sum(step['reward'] for step in trajectory)
        neg_length = -len(trajectory)
        mean_action_mag = -np.mean([np.linalg.norm(step['action']) for step in trajectory])
        mean_gripper_obj_dist = -np.mean([
            np.linalg.norm(step['state'][0:3] - step['state'][3:6])
            for step in trajectory
        ])
        return np.array([total_reward, neg_length, mean_action_mag, mean_gripper_obj_dist], dtype=np.float32)

    def get_preference(self, trajectory_a, trajectory_b):
        fa = self.extract_features(trajectory_a)
        fb = self.extract_features(trajectory_b)
        score_a = np.dot(self.weights, fa) + np.random.normal(0, self.noise_level)
        score_b = np.dot(self.weights, fb) + np.random.normal(0, self.noise_level)
        return 0 if score_a > score_b else 1

    def get_preference_probability(self, trajectory_a, trajectory_b):
        fa = self.extract_features(trajectory_a)
        fb = self.extract_features(trajectory_b)
        logit = (np.dot(self.weights, fa) - np.dot(self.weights, fb)) / self.noise_level
        prob = 1 / (1 + np.exp(-logit))
        return prob

    def get_weights(self):
        return self.weights.copy()

class LinearPreferenceModel:
    """
    Linear model for learning aggregated preferences from trajectory features.
    Features: [total_reward, -length, -mean_action_magnitude, -mean_gripper_obj_dist]
    Weights are learned via logistic regression on preference data.
    """
    def __init__(self, feature_dim=4, lr=1e-2):
        self.weights = torch.nn.Parameter(torch.randn(feature_dim), requires_grad=True)
        self.optimizer = optim.Adam([self.weights], lr=lr)
        self.preference_data = []  # List of (features_a, features_b, preference)

    @staticmethod
    def extract_features(trajectory):
        # total reward
        total_reward = sum(step['reward'] for step in trajectory)
        # -length (shorter is better)
        neg_length = -len(trajectory)
        # -mean action magnitude (safer)
        mean_action_mag = -np.mean([np.linalg.norm(step['action']) for step in trajectory])
        # -mean gripper-object distance (closer is better)
        # Assume state[0:3] is gripper pos, state[3:6] is object pos
        mean_gripper_obj_dist = -np.mean([
            np.linalg.norm(step['state'][0:3] - step['state'][3:6])
            for step in trajectory
        ])
        return np.array([total_reward, neg_length, mean_action_mag, mean_gripper_obj_dist], dtype=np.float32)

    def add_preference(self, trajectory_a, trajectory_b, preference):
        features_a = self.extract_features(trajectory_a)
        features_b = self.extract_features(trajectory_b)
        self.preference_data.append((features_a, features_b, preference))

    def train(self, epochs=100, batch_size=32):
        if len(self.preference_data) < 2:
            return
        for epoch in range(epochs):
            total_loss = 0
            indices = np.random.choice(len(self.preference_data), min(batch_size, len(self.preference_data)), replace=False)
            for idx in indices:
                fa, fb, pref = self.preference_data[idx]
                fa = torch.tensor(fa, dtype=torch.float32)
                fb = torch.tensor(fb, dtype=torch.float32)
                score_a = torch.dot(self.weights, fa)
                score_b = torch.dot(self.weights, fb)
                logit = score_a - score_b
                prob_a = torch.sigmoid(logit)
                target = torch.tensor(1.0 - pref, dtype=torch.float32)  # 0: A preferred, 1: B preferred
                loss = F.binary_cross_entropy(prob_a, target)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
            if epoch % 20 == 0:
                print(f"[LinearPref] Epoch {epoch}, Loss: {total_loss/len(indices):.4f}")

    def compare(self, trajectory_a, trajectory_b):
        fa = torch.tensor(self.extract_features(trajectory_a), dtype=torch.float32)
        fb = torch.tensor(self.extract_features(trajectory_b), dtype=torch.float32)
        score_a = torch.dot(self.weights, fa)
        score_b = torch.dot(self.weights, fb)
        prob_a = torch.sigmoid(score_a - score_b).item()
        return prob_a

    def get_weights(self):
        return self.weights.detach().cpu().numpy() 