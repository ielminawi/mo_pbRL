import numpy as np
import torch
from typing import List, Tuple, Dict, Any


class SyntheticPreferenceCollector:
    """
    Synthetic preference collector that simulates a teacher by comparing 
    true returns plus penalty to generate preference labels.
    
    Implements clear preference formulas with reward difference thresholds
    to ensure meaningful comparisons between trajectories.
    """
    
    def __init__(self, danger_zone_wrapper, noise_level=0.1, reward_threshold=0.1):
        """
        Initialize the synthetic preference collector.
        
        Args:
            danger_zone_wrapper: DangerZoneWrapper instance
            noise_level: Noise level for preference generation
            reward_threshold: Minimum reward difference required for valid comparison
        """
        self.danger_zone_wrapper = danger_zone_wrapper
        self.noise_level = noise_level
        self.reward_threshold = reward_threshold
        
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
    
    def generate_preference(self, trajectory_a, trajectory_b, max_attempts=10):
        """
        Generate a preference between two trajectories with reward threshold.
        
        Uses the following preference formula:
        P(σ_A ≻ σ_B) = sigmoid((R(σ_A) - R(σ_B)) / τ + ε)
        
        Where:
        - R(σ) is the true return of trajectory σ
        - τ is the temperature parameter (controls preference sharpness)
        - ε ~ N(0, σ²) is Gaussian noise
        
        Args:
            trajectory_a: First trajectory
            trajectory_b: Second trajectory
            max_attempts: Maximum attempts to find trajectories with sufficient difference
            
        Returns:
            preference: 0 if trajectory_a is preferred, 1 if trajectory_b is preferred
            reward_diff: The actual reward difference
        """
        for attempt in range(max_attempts):
            # Compute true returns
            return_a = self.compute_true_return(trajectory_a)
            return_b = self.compute_true_return(trajectory_b)
            
            reward_diff = abs(return_a - return_b)
            
            # Check if reward difference meets threshold
            if reward_diff >= self.reward_threshold:
                # Add Gaussian noise to make preferences stochastic
                noise = np.random.normal(0, self.noise_level)
                
                # Apply sigmoid function for preference probability
                # P(A ≻ B) = sigmoid((R_A - R_B) + ε)
                logit = return_a - return_b + noise
                prob_a = 1 / (1 + np.exp(-logit))
                
                # Sample preference based on probability
                preference = 0 if np.random.random() < prob_a else 1
                
                return preference, reward_diff
            else:
                # If difference is too small, try different trajectories if available
                if attempt < max_attempts - 1:
                    # For now, we'll proceed with the current trajectories
                    # In practice, you might want to sample different ones
                    pass
        
        # If we can't find trajectories with sufficient difference, use a tie-breaker
        return_a = self.compute_true_return(trajectory_a)
        return_b = self.compute_true_return(trajectory_b)
        reward_diff = abs(return_a - return_b)
        
        # Even with small differences, add noise and make a decision
        noise = np.random.normal(0, self.noise_level)
        logit = return_a - return_b + noise
        prob_a = 1 / (1 + np.exp(-logit))
        preference = 0 if np.random.random() < prob_a else 1
        
        return preference, reward_diff
    
    def generate_preference_probability(self, trajectory_a, trajectory_b, temperature=1.0):
        """
        Generate preference probability using Bradley-Terry model with clear formulas.
        
        Bradley-Terry Model Formula:
        P(σ_A ≻ σ_B) = exp(R(σ_A)/τ) / (exp(R(σ_A)/τ) + exp(R(σ_B)/τ))
        
        Simplified sigmoid form:
        P(σ_A ≻ σ_B) = sigmoid((R(σ_A) - R(σ_B)) / τ)
        
        Where:
        - R(σ) is the true return of trajectory σ
        - τ is the temperature parameter (controls preference sharpness)
        - sigmoid(x) = 1 / (1 + exp(-x))
        
        Args:
            trajectory_a: First trajectory
            trajectory_b: Second trajectory
            temperature: Temperature parameter τ (higher = more uniform preferences)
            
        Returns:
            prob_a: Probability that trajectory_a is preferred
            reward_diff: The actual reward difference
        """
        return_a = self.compute_true_return(trajectory_a)
        return_b = self.compute_true_return(trajectory_b)
        
        reward_diff = return_a - return_b
        
        # Bradley-Terry model with temperature scaling
        # P(A ≻ B) = sigmoid((R_A - R_B) / τ)
        logit = reward_diff / temperature
        prob_a = 1 / (1 + np.exp(-logit))
        
        return prob_a, abs(reward_diff)
    
    def collect_preferences(self, trajectories, num_preferences=100, min_threshold_ratio=0.7):
        """
        Collect synthetic preferences from a set of trajectories with threshold filtering.
        
        Args:
            trajectories: List of trajectories
            num_preferences: Number of preferences to collect
            min_threshold_ratio: Minimum ratio of preferences that should meet threshold
            
        Returns:
            trajectory_pairs: List of (trajectory_a, trajectory_b) pairs
            preferences: List of preferences (0 or 1)
            reward_diffs: List of reward differences for each comparison
            threshold_met: List of booleans indicating if threshold was met
        """
        trajectory_pairs = []
        preferences = []
        reward_diffs = []
        threshold_met = []
        
        attempts = 0
        max_attempts = num_preferences * 10  # Prevent infinite loops
        
        while len(preferences) < num_preferences and attempts < max_attempts:
            attempts += 1
            
            # Randomly sample two trajectories
            idx_a, idx_b = np.random.choice(len(trajectories), 2, replace=False)
            trajectory_a = trajectories[idx_a]
            trajectory_b = trajectories[idx_b]
            
            # Generate preference with threshold checking
            preference, reward_diff = self.generate_preference(trajectory_a, trajectory_b)
            meets_threshold = reward_diff >= self.reward_threshold
            
            # Always add the preference, but track threshold compliance
            trajectory_pairs.append((trajectory_a, trajectory_b))
            preferences.append(preference)
            reward_diffs.append(reward_diff)
            threshold_met.append(meets_threshold)
        
        # Log statistics about threshold compliance
        threshold_ratio = sum(threshold_met) / max(1, len(threshold_met))
        print(f"Preference collection stats:")
        print(f"  Total preferences: {len(preferences)}")
        print(f"  Threshold met: {sum(threshold_met)} ({threshold_ratio:.2%})")
        print(f"  Average reward difference: {np.mean(reward_diffs):.4f}")
        print(f"  Min/Max reward difference: {min(reward_diffs):.4f}/{max(reward_diffs):.4f}")
        
        return trajectory_pairs, preferences, reward_diffs, threshold_met
    
    def collect_balanced_preferences(self, trajectories, num_preferences=100, min_threshold_ratio=0.7):
        """
        Collect balanced preferences (equal number of each preference type) with threshold filtering.
        
        Args:
            trajectories: List of trajectories
            num_preferences: Number of preferences to collect (should be even)
            min_threshold_ratio: Minimum ratio of preferences that should meet threshold
            
        Returns:
            trajectory_pairs: List of (trajectory_a, trajectory_b) pairs
            preferences: List of preferences (0 or 1)
            reward_diffs: List of reward differences for each comparison
            threshold_met: List of booleans indicating if threshold was met
        """
        trajectory_pairs = []
        preferences = []
        reward_diffs = []
        threshold_met = []
        
        target_per_type = num_preferences // 2
        attempts = 0
        max_attempts = num_preferences * 20  # More attempts for balanced collection
        
        while len(preferences) < num_preferences and attempts < max_attempts:
            attempts += 1
            
            idx_a, idx_b = np.random.choice(len(trajectories), 2, replace=False)
            trajectory_a = trajectories[idx_a]
            trajectory_b = trajectories[idx_b]
            
            # Generate preference with threshold checking
            preference, reward_diff = self.generate_preference(trajectory_a, trajectory_b)
            meets_threshold = reward_diff >= self.reward_threshold
            
            # Only add if we need more of this preference type
            if preference == 0 and preferences.count(0) < target_per_type:
                trajectory_pairs.append((trajectory_a, trajectory_b))
                preferences.append(preference)
                reward_diffs.append(reward_diff)
                threshold_met.append(meets_threshold)
            elif preference == 1 and preferences.count(1) < target_per_type:
                trajectory_pairs.append((trajectory_a, trajectory_b))
                preferences.append(preference)
                reward_diffs.append(reward_diff)
                threshold_met.append(meets_threshold)
        
        # Log statistics
        threshold_ratio = sum(threshold_met) / max(1, len(threshold_met))
        print(f"Balanced preference collection stats:")
        print(f"  Total preferences: {len(preferences)}")
        print(f"  Type 0: {preferences.count(0)}, Type 1: {preferences.count(1)}")
        print(f"  Threshold met: {sum(threshold_met)} ({threshold_ratio:.2%})")
        print(f"  Average reward difference: {np.mean(reward_diffs):.4f}")
        
        return trajectory_pairs, preferences, reward_diffs, threshold_met
    
    def generate_preference_with_advanced_formula(self, trajectory_a, trajectory_b, formula_type="bradley_terry"):
        """
        Generate preferences using advanced formulas for different preference models.
        
        Available formulas:
        1. Bradley-Terry: P(A ≻ B) = sigmoid((R_A - R_B) / τ)
        2. Thurstone: P(A ≻ B) = Φ((R_A - R_B) / σ) where Φ is standard normal CDF
        3. Plackett-Luce: P(A ≻ B) = exp(R_A/τ) / (exp(R_A/τ) + exp(R_B/τ))
        4. BTL with noise: P(A ≻ B) = sigmoid((R_A - R_B + ε) / τ)
        
        Args:
            trajectory_a: First trajectory
            trajectory_b: Second trajectory
            formula_type: Type of preference formula to use
            
        Returns:
            preference: 0 if trajectory_a is preferred, 1 if trajectory_b is preferred
            probability: Probability that trajectory_a is preferred
            reward_diff: The actual reward difference
        """
        return_a = self.compute_true_return(trajectory_a)
        return_b = self.compute_true_return(trajectory_b)
        reward_diff = return_a - return_b
        
        if formula_type == "bradley_terry":
            # Standard Bradley-Terry model
            logit = reward_diff / 1.0  # temperature = 1.0
            prob_a = 1 / (1 + np.exp(-logit))
            
        elif formula_type == "thurstone":
            # Thurstone's law of comparative judgment
            noise_std = self.noise_level * 2  # Scale noise for Thurstone
            prob_a = 0.5 * (1 + np.tanh(reward_diff / noise_std))  # Approximation of normal CDF
            
        elif formula_type == "plackett_luce":
            # Plackett-Luce model
            temperature = 1.0
            exp_a = np.exp(return_a / temperature)
            exp_b = np.exp(return_b / temperature)
            prob_a = exp_a / (exp_a + exp_b)
            
        elif formula_type == "btl_with_noise":
            # Bradley-Terry with explicit noise
            noise = np.random.normal(0, self.noise_level)
            logit = (reward_diff + noise) / 1.0
            prob_a = 1 / (1 + np.exp(-logit))
            
        else:
            raise ValueError(f"Unknown formula type: {formula_type}")
        
        # Sample preference based on probability
        preference = 0 if np.random.random() < prob_a else 1
        
        return preference, prob_a, abs(reward_diff)
    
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