import gymnasium as gym
import gymnasium_robotics
import numpy as np
from danger_zone_wrapper import DangerZoneWrapper
from aggregated_reward_model import AggregatedRewardModel
from synthetic_preference_collector import SyntheticPreferenceCollector

# Register robotics environments
gym.register_envs(gymnasium_robotics)

def test_danger_zone_wrapper():
    """Test the danger zone wrapper."""
    print("Testing Danger Zone Wrapper...")
    
    # Try different environment versions
    env_names = ["FetchPush-v3", "FetchPush-v2", "FetchPush-v1"]
    env = None
    
    for env_name in env_names:
        try:
            print(f"Trying {env_name}...")
            env = gym.make(env_name)
            print(f"✓ Successfully created {env_name}")
            break
        except Exception as e:
            print(f"✗ Failed to create {env_name}: {e}")
            continue
    
    if env is None:
        print("❌ Could not create any FetchPush environment. Please install mujoco-py or use a different environment.")
        return False
    
    # Wrap with danger zone
    env = DangerZoneWrapper(env, danger_penalty=-10.0)
    
    # Reset environment
    obs, info = env.reset()
    print(f"Initial observation shape: {obs['observation'].shape}")
    
    # Run a few steps to test
    total_reward = 0
    danger_incursions = 0
    
    for step in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        total_reward += reward
        
        # Check if block is in danger zone
        if info.get('in_danger_zone', False):
            danger_incursions += 1
            print(f"Step {step}: Block entered danger zone! Reward: {reward}")
        
        if terminated or truncated:
            obs, info = env.reset()
            break
    
    print(f"Total reward: {total_reward}")
    print(f"Danger incursions: {danger_incursions}")
    print(f"Danger zone stats: {env.get_danger_zone_stats()}")
    
    env.close()
    return True

def test_reward_model():
    """Test the aggregated reward model."""
    print("\nTesting Aggregated Reward Model...")
    
    # Create reward model
    state_dim = 25  # Adjust based on actual observation space
    reward_model = AggregatedRewardModel(state_dim=state_dim)
    
    # Create dummy trajectory
    trajectory = []
    for i in range(10):
        step = {
            'state': np.random.randn(state_dim),
            'action': np.random.randn(4),
            'reward': np.random.randn()
        }
        trajectory.append(step)
    
    # Test trajectory reward computation
    reward = reward_model.compute_trajectory_reward(trajectory)
    print(f"Trajectory reward: {reward}")
    
    # Test component weights
    weights = reward_model.get_component_weights()
    print(f"Component weights: {weights}")
    
    return True

def test_preference_collector():
    """Test the synthetic preference collector."""
    print("\nTesting Synthetic Preference Collector...")
    
    # Try to create environment
    env_names = ["FetchPush-v3", "FetchPush-v2", "FetchPush-v1"]
    env = None
    
    for env_name in env_names:
        try:
            env = gym.make(env_name)
            print(f"✓ Using {env_name} for preference collector test")
            break
        except Exception:
            continue
    
    if env is None:
        print("❌ Could not create environment for preference collector test")
        return False
    
    # Create preference collector
    env = DangerZoneWrapper(env, danger_penalty=-10.0)
    preference_collector = SyntheticPreferenceCollector(env)
    
    # Create dummy trajectories
    trajectories = []
    for _ in range(5):
        trajectory = []
        obs, _ = env.reset()
        
        for step in range(20):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            step_info = {
                'state': obs['observation'],
                'action': action,
                'reward': reward
            }
            trajectory.append(step_info)
            
            if terminated or truncated:
                break
        
        trajectories.append(trajectory)
    
    # Test preference collection
    trajectory_pairs, preferences = preference_collector.collect_preferences(trajectories, num_preferences=10)
    print(f"Collected {len(preferences)} preferences")
    print(f"Preference distribution: {np.bincount(preferences)}")
    
    # Test trajectory statistics
    stats = preference_collector.get_trajectory_statistics(trajectories)
    print(f"Trajectory statistics: {stats}")
    
    env.close()
    return True

def main():
    """Main function to run all tests."""
    print("Running Danger Zone PbRL Demo...")
    
    # Test danger zone wrapper
    success = test_danger_zone_wrapper()
    if not success:
        print("\n⚠️  Danger zone wrapper test failed. This might be due to missing mujoco-py.")
        print("   Please install mujoco-py or use a different environment.")
        print("   You can still test the reward model and preference collector components.")
    
    # Test reward model
    test_reward_model()
    
    # Test preference collector
    test_preference_collector()
    
    print("\nDemo completed!")

if __name__ == "__main__":
    main() 