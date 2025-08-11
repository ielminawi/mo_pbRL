import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class AggregatedRewardModel(nn.Module):
    """
    Aggregated reward model that learns a scalar reward combining:
    1. Goal-reach component (distance to target)
    2. Danger-avoidance component (negative for block in patch)
    3. Interaction term capturing their non-linear trade-off
    """
    
    def __init__(self, state_dim, hidden_dim=256, learning_rate=1e-3):
        super(AggregatedRewardModel, self).__init__()
        
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        
        # Main reward network
        self.reward_network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Component networks for interpretability
        self.goal_reach_network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self.danger_avoidance_network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self.interaction_network = nn.Sequential(
            nn.Linear(2, hidden_dim // 2),  # Takes goal and danger components
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # Aggregation weights (learnable)
        self.goal_weight = nn.Parameter(torch.tensor(1.0))
        self.danger_weight = nn.Parameter(torch.tensor(1.0))
        self.interaction_weight = nn.Parameter(torch.tensor(0.5))
        
        # Optimizer
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        
    def forward(self, state):
        """
        Forward pass through the aggregated reward model.
        
        Args:
            state: State tensor of shape (batch_size, state_dim)
            
        Returns:
            reward: Scalar reward tensor
        """
        # Compute individual components
        goal_component = self.goal_reach_network(state)
        danger_component = self.danger_avoidance_network(state)
        
        # Compute interaction term
        components = torch.cat([goal_component, danger_component], dim=-1)
        interaction_component = self.interaction_network(components)
        
        # Aggregate components with learnable weights
        aggregated_reward = (self.goal_weight * goal_component + 
                           self.danger_weight * danger_component + 
                           self.interaction_weight * interaction_component)
        
        # Return scalar (squeeze to remove batch dimension)
        if aggregated_reward.dim() > 0:
            aggregated_reward = aggregated_reward.squeeze()
        
        # Ensure it's a scalar tensor
        if aggregated_reward.dim() > 0:
            aggregated_reward = aggregated_reward.mean()
        
        return aggregated_reward
    
    def compute_trajectory_reward(self, trajectory, gamma=0.99):
        """
        Compute discounted reward for a trajectory.
        
        Args:
            trajectory: List of dictionaries with 'state' keys
            gamma: Discount factor
            
        Returns:
            total_reward: Scalar reward for the trajectory
        """
        if not trajectory:
            return torch.tensor(0.0)
        
        total_reward = 0.0
        discount = 1.0
        
        for step in trajectory:
            state = torch.FloatTensor(step['state']).unsqueeze(0)
            with torch.no_grad():
                reward = self.forward(state).item()
            total_reward += discount * reward
            discount *= gamma
        
        return torch.tensor(total_reward)
    
    def compute_trajectory_reward_grad(self, trajectory, gamma=0.99):
        """
        Compute discounted reward for a trajectory with gradients.
        
        Args:
            trajectory: List of dictionaries with 'state' keys
            gamma: Discount factor
            
        Returns:
            total_reward: Scalar reward tensor with gradients
        """
        if not trajectory:
            return torch.tensor(0.0, requires_grad=True)
        
        total_reward = torch.tensor(0.0, requires_grad=True)
        discount = 1.0
        
        for step in trajectory:
            state = torch.FloatTensor(step['state']).unsqueeze(0)
            reward = self.forward(state)
            
            # Ensure reward is scalar
            if reward.dim() > 0:
                reward = reward.squeeze()
            
            total_reward = total_reward + discount * reward
            discount *= gamma
        
        return total_reward
    
    def train_on_preferences(self, trajectory_pairs, preferences, epochs=100, batch_size=32):
        """
        Train the reward model using preference data.
        
        Args:
            trajectory_pairs: List of (trajectory_a, trajectory_b) pairs
            preferences: List of preferences (0 for trajectory_a, 1 for trajectory_b)
            epochs: Number of training epochs
            batch_size: Batch size for training
        """
        if len(trajectory_pairs) == 0:
            return
        
        self.train()
        
        for epoch in range(epochs):
            total_loss = 0
            num_batches = 0
            
            # Sample batch of preferences
            indices = np.random.choice(len(preferences), 
                                     min(batch_size, len(preferences)), 
                                     replace=False)
            
            for idx in indices:
                traj_a, traj_b = trajectory_pairs[idx]
                preference = preferences[idx]
                
                # Compute rewards for both trajectories
                reward_a = self.compute_trajectory_reward_grad(traj_a)
                reward_b = self.compute_trajectory_reward_grad(traj_b)
                
                # Bradley-Terry likelihood: P(σ_i ≻ σ_j) = σ(R_θ(σ_i) - R_θ(σ_j))
                logit = reward_a - reward_b
                prob_a = torch.sigmoid(logit)
                
                # Target probability (0 for trajectory_a preferred, 1 for trajectory_b preferred)
                target_prob = torch.tensor(1.0 - preference, dtype=torch.float32)
                
                # Ensure tensors are scalar and have the same shape
                if prob_a.dim() > 0:
                    prob_a = prob_a.squeeze()
                if target_prob.dim() > 0:
                    target_prob = target_prob.squeeze()
                
                # Binary cross-entropy loss - ensure both are 1D tensors
                prob_a = prob_a.unsqueeze(0) if prob_a.dim() == 0 else prob_a
                target_prob = target_prob.unsqueeze(0) if target_prob.dim() == 0 else target_prob
                
                loss = F.binary_cross_entropy(prob_a, target_prob)
                total_loss += loss.item()
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                num_batches += 1
            
            if num_batches > 0:
                avg_loss = total_loss / num_batches
                if epoch % 10 == 0:
                    print(f"Epoch {epoch}, Average Loss: {avg_loss:.4f}")
    
    def get_component_weights(self):
        """Get the learned component weights."""
        return {
            'goal_weight': self.goal_weight.item(),
            'danger_weight': self.danger_weight.item(),
            'interaction_weight': self.interaction_weight.item()
        }
    
    def save_model(self, filepath):
        """Save the model to a file."""
        torch.save(self.state_dict(), filepath)
    
    def load_model(self, filepath):
        """Load the model from a file."""
        self.load_state_dict(torch.load(filepath)) 