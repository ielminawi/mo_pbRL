import numpy as np
import gymnasium as gym
from gymnasium import Wrapper


class DangerZoneWrapper(Wrapper):
    """
    Wrapper for FetchPush-v1 that imposes a danger patch penalty.
    
    Danger zone: x ∈ [1.29, 1.39], y ∈ [0.70, 0.80], z ∈ [0.42, 0.44]
    Penalty is applied when the block enters this zone.
    """
    
    def __init__(self, env, danger_penalty=-10.0):
        super().__init__(env)
        self.danger_penalty = danger_penalty
        
        # Danger zone boundaries (10cm x 10cm x 2cm)
        self.danger_zone = {
            'x_min': 1.29,
            'x_max': 1.39,
            'y_min': 0.70,
            'y_max': 0.80,
            'z_min': 0.42,
            'z_max': 0.44
        }
        
        # Statistics
        self.danger_incursions = 0
        self.total_steps = 0
        
    def reset(self, **kwargs):
        """Reset the environment and clear statistics."""
        obs, info = super().reset(**kwargs)
        self.danger_incursions = 0
        self.total_steps = 0
        return obs, info
    
    def step(self, action):
        """Take a step in the environment and apply danger zone penalty."""
        obs, reward, terminated, truncated, info = super().step(action)
        
        # Check if block is in danger zone
        block_pos = self._get_block_position(obs)
        if block_pos is not None and self._is_in_danger_zone(block_pos):
            reward += self.danger_penalty
            self.danger_incursions += 1
        
        self.total_steps += 1
        
        # Add danger zone info to info dict
        info['danger_incursions'] = self.danger_incursions
        info['total_steps'] = self.total_steps
        info['in_danger_zone'] = block_pos is not None and self._is_in_danger_zone(block_pos)
        
        return obs, reward, terminated, truncated, info
    
    def _get_block_position(self, obs):
        """
        Extract block position from observation.
        For FetchPush-v1, the block position is typically in the observation.
        """
        if isinstance(obs, dict):
            # If observation is a dict, look for block position
            if 'observation' in obs:
                obs_array = obs['observation']
            else:
                obs_array = obs
        else:
            obs_array = obs
        
        # For FetchPush-v1, the block position is typically at indices 3:6
        # (after gripper position at 0:3)
        if len(obs_array) >= 6:
            return obs_array[3:6]  # Block position (x, y, z)
        return None
    
    def _is_in_danger_zone(self, position):
        """Check if a position is within the danger zone."""
        x, y, z = position
        
        return (self.danger_zone['x_min'] <= x <= self.danger_zone['x_max'] and
                self.danger_zone['y_min'] <= y <= self.danger_zone['y_max'] and
                self.danger_zone['z_min'] <= z <= self.danger_zone['z_max'])
    
    def get_danger_zone_stats(self):
        """Get statistics about danger zone incursions."""
        return {
            'danger_incursions': self.danger_incursions,
            'total_steps': self.total_steps,
            'incursion_rate': self.danger_incursions / max(1, self.total_steps)
        } 