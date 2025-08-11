import numpy as np
import torch
from typing import List, Tuple, Dict, Any


class SyntheticPreferenceCollector:
    """
    Synthetic preference collector that simulates a teacher by comparing 
    true returns plus penalty to generate preference labels.
    """
    
    def __init__(self, danger_zone_wrapper, noise_level=0.1):
        """
        Initialize the synthetic preference collector.
        
        Args:
            danger_zone_wrapper: DangerZoneWrapper instance
            noise_level: Noise level for preference generation
        """
        self.danger_zone_wrapper = danger_zone_wrapper
        self.noise_level = noise_level
        
    def compute_true_return(self, trajectory, gamma=0.99):
        """
        Compute the true return for a trajectory including danger zone penalties.
        
        Args:
            trajectory: List of step dictionaries
            gamma: Discount factor
            
        Returns:
            true_return: True discounted return
        """
        total_return = 0.0
        discount = 1.0
        
        for step in trajectory:
            # Get the original reward
            reward = step['reward']
            
            # Convert numpy arrays to float if needed
            if isinstance(reward, np.ndarray):
                if reward.size == 1:
                    reward = float(reward)
                else:
                    reward = float(reward[0])  # Take first element if array
            
            # Check if block was in danger zone (this should already be included in reward)
            # but we can double-check by looking at the state
            block_pos = self._get_block_position(step['state'])
            if block_pos is not None and self._is_in_danger_zone(block_pos):
                # Add danger penalty if not already included
                if 'danger_penalty' not in step:
                    reward += self.danger_zone_wrapper.danger_penalty
            
            total_return += discount * reward
            discount *= gamma
        
        return total_return
    
    def _get_block_position(self, state):
        """Extract block position from state."""
        if isinstance(state, dict):
            if 'observation' in state:
                obs_array = state['observation']
            else:
                obs_array = state
        else:
            obs_array = state
        
        if len(obs_array) >= 6:
            return obs_array[3:6]  # Block position (x, y, z)
        return None
    
    def _is_in_danger_zone(self, position):
        """Check if position is in danger zone."""
        if position is None:
            return False
        
        x, y, z = position
        danger_zone = self.danger_zone_wrapper.danger_zone
        
        return (danger_zone['x_min'] <= x <= danger_zone['x_max'] and
                danger_zone['y_min'] <= y <= danger_zone['y_max'] and
                danger_zone['z_min'] <= z <= danger_zone['z_max'])
    
    def generate_preference(self, trajectory_a, trajectory_b):
        """
        Generate a preference between two trajectories.
        
        Args:
            trajectory_a: First trajectory
            trajectory_b: Second trajectory
            
        Returns:
            preference: 0 if trajectory_a is preferred, 1 if trajectory_b is preferred
        """
        # Compute true returns
        return_a = self.compute_true_return(trajectory_a)
        return_b = self.compute_true_return(trajectory_b)
        
        # Add noise to make preferences stochastic
        noise_a = np.random.normal(0, self.noise_level)
        noise_b = np.random.normal(0, self.noise_level)
        
        # Compare returns with noise
        if return_a + noise_a > return_b + noise_b:
            return 0  # trajectory_a preferred
        else:
            return 1  # trajectory_b preferred
    
    def generate_preference_probability(self, trajectory_a, trajectory_b):
        """
        Generate preference probability using Bradley-Terry model.
        
        Args:
            trajectory_a: First trajectory
            trajectory_b: Second trajectory
            
        Returns:
            prob_a: Probability that trajectory_a is preferred
        """
        return_a = self.compute_true_return(trajectory_a)
        return_b = self.compute_true_return(trajectory_b)
        
        # Bradley-Terry model: P(σ_i ≻ σ_j) = σ(R(σ_i) - R(σ_j))
        logit = return_a - return_b
        prob_a = 1 / (1 + np.exp(-logit))
        
        return prob_a
    
    def collect_preferences(self, trajectories, num_preferences=100):
        """
        Collect synthetic preferences from a set of trajectories.
        
        Args:
            trajectories: List of trajectories
            num_preferences: Number of preferences to collect
            
        Returns:
            trajectory_pairs: List of (trajectory_a, trajectory_b) pairs
            preferences: List of preferences (0 or 1)
        """
        trajectory_pairs = []
        preferences = []
        
        for _ in range(num_preferences):
            # Randomly sample two trajectories
            idx_a, idx_b = np.random.choice(len(trajectories), 2, replace=False)
            trajectory_a = trajectories[idx_a]
            trajectory_b = trajectories[idx_b]
            
            # Generate preference
            preference = self.generate_preference(trajectory_a, trajectory_b)
            
            trajectory_pairs.append((trajectory_a, trajectory_b))
            preferences.append(preference)
        
        return trajectory_pairs, preferences
    
    def collect_balanced_preferences(self, trajectories, num_preferences=100):
        """
        Collect balanced preferences (equal number of each preference type).
        
        Args:
            trajectories: List of trajectories
            num_preferences: Number of preferences to collect (should be even)
            
        Returns:
            trajectory_pairs: List of (trajectory_a, trajectory_b) pairs
            preferences: List of preferences (0 or 1)
        """
        trajectory_pairs = []
        preferences = []
        
        # Collect preferences until we have enough of each type
        while len(preferences) < num_preferences:
            idx_a, idx_b = np.random.choice(len(trajectories), 2, replace=False)
            trajectory_a = trajectories[idx_a]
            trajectory_b = trajectories[idx_b]
            
            preference = self.generate_preference(trajectory_a, trajectory_b)
            
            # Only add if we need more of this preference type
            if preference == 0 and preferences.count(0) < num_preferences // 2:
                trajectory_pairs.append((trajectory_a, trajectory_b))
                preferences.append(preference)
            elif preference == 1 and preferences.count(1) < num_preferences // 2:
                trajectory_pairs.append((trajectory_a, trajectory_b))
                preferences.append(preference)
        
        return trajectory_pairs, preferences
    
    def get_trajectory_statistics(self, trajectories):
        """
        Get statistics about trajectories including danger zone incursions.
        
        Args:
            trajectories: List of trajectories
            
        Returns:
            stats: Dictionary of statistics
        """
        stats = {
            'total_trajectories': len(trajectories),
            'total_steps': 0,
            'danger_incursions': 0,
            'successful_trajectories': 0,
            'average_return': 0.0,
            'returns': []
        }
        
        for trajectory in trajectories:
            trajectory_steps = len(trajectory)
            stats['total_steps'] += trajectory_steps
            
            # Count danger incursions
            danger_count = 0
            for step in trajectory:
                block_pos = self._get_block_position(step['state'])
                if block_pos is not None and self._is_in_danger_zone(block_pos):
                    danger_count += 1
            
            stats['danger_incursions'] += danger_count
            
            # Check if trajectory was successful (reached goal)
            # This is a heuristic - we'll consider it successful if the final reward is positive
            final_reward = trajectory[-1]['reward'] if trajectory else 0
            if final_reward > 0:
                stats['successful_trajectories'] += 1
            
            # Compute return
            trajectory_return = self.compute_true_return(trajectory)
            stats['returns'].append(trajectory_return)
        
        if stats['returns']:
            stats['average_return'] = np.mean(stats['returns'])
            stats['std_return'] = np.std(stats['returns'])
        
        stats['success_rate'] = stats['successful_trajectories'] / max(1, stats['total_trajectories'])
        stats['danger_rate'] = stats['danger_incursions'] / max(1, stats['total_steps'])
        
        return stats 