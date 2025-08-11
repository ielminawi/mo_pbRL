#!/usr/bin/env python3
"""
Test script to verify the PbRL implementation works correctly.
"""

import sys
import traceback
import numpy as np
import torch

def test_imports():
    """Test that all required modules can be imported."""
    print("Testing imports...")
    
    try:
        import gymnasium as gym
        import gymnasium_robotics
        print("✓ Gymnasium and robotics environments imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import gymnasium: {e}")
        return False
    
    try:
        from danger_zone_wrapper import DangerZoneWrapper
        print("✓ DangerZoneWrapper imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import DangerZoneWrapper: {e}")
        return False
    
    try:
        from aggregated_reward_model import AggregatedRewardModel
        print("✓ AggregatedRewardModel imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import AggregatedRewardModel: {e}")
        return False
    
    try:
        from synthetic_preference_collector import SyntheticPreferenceCollector
        print("✓ SyntheticPreferenceCollector imported successfully")
    except ImportError as e:
        print(f"✗ Failed to import SyntheticPreferenceCollector: {e}")
        return False
    
    return True

def test_danger_zone_wrapper():
    """Test the danger zone wrapper."""
    print("\nTesting DangerZoneWrapper...")
    
    try:
        import gymnasium as gym
        import gymnasium_robotics
        from danger_zone_wrapper import DangerZoneWrapper
        
        # Register environments
        gym.register_envs(gymnasium_robotics)
        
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
        
        # Test reset
        obs, info = env.reset()
        print(f"✓ Environment reset successful, observation shape: {obs['observation'].shape}")
        
        # Test step
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"✓ Environment step successful, reward: {reward}")
        
        # Test danger zone detection
        stats = env.get_danger_zone_stats()
        print(f"✓ Danger zone stats: {stats}")
        
        env.close()
        return True
        
    except Exception as e:
        print(f"✗ DangerZoneWrapper test failed: {e}")
        traceback.print_exc()
        return False

def test_reward_model():
    """Test the aggregated reward model."""
    print("\nTesting AggregatedRewardModel...")
    
    try:
        from aggregated_reward_model import AggregatedRewardModel
        
        # Create model
        state_dim = 25
        model = AggregatedRewardModel(state_dim=state_dim)
        print(f"✓ Model created successfully with state_dim={state_dim}")
        
        # Test forward pass
        state = torch.randn(1, state_dim)
        reward = model(state)
        print(f"✓ Forward pass successful, reward shape: {reward.shape}")
        
        # Test trajectory reward computation
        trajectory = []
        for i in range(5):
            step = {
                'state': np.random.randn(state_dim),
                'action': np.random.randn(4),
                'reward': np.random.randn()
            }
            trajectory.append(step)
        
        reward = model.compute_trajectory_reward(trajectory)
        print(f"✓ Trajectory reward computation successful: {reward}")
        
        # Test component weights
        weights = model.get_component_weights()
        print(f"✓ Component weights: {weights}")
        
        return True
        
    except Exception as e:
        print(f"✗ AggregatedRewardModel test failed: {e}")
        traceback.print_exc()
        return False

def test_preference_collector():
    """Test the synthetic preference collector."""
    print("\nTesting SyntheticPreferenceCollector...")
    
    try:
        import gymnasium as gym
        import gymnasium_robotics
        from danger_zone_wrapper import DangerZoneWrapper
        from synthetic_preference_collector import SyntheticPreferenceCollector
        
        # Register environments
        gym.register_envs(gymnasium_robotics)
        
        # Try different environment versions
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
        
        print("✓ Preference collector created successfully")
        
        # Create dummy trajectories
        trajectories = []
        for _ in range(3):
            trajectory = []
            obs, _ = env.reset()
            
            for step in range(10):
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
        
        print(f"✓ Created {len(trajectories)} dummy trajectories")
        
        # Test preference collection
        trajectory_pairs, preferences = preference_collector.collect_preferences(trajectories, num_preferences=5)
        print(f"✓ Collected {len(preferences)} preferences")
        
        # Test statistics
        stats = preference_collector.get_trajectory_statistics(trajectories)
        print(f"✓ Trajectory statistics: {stats}")
        
        env.close()
        return True
        
    except Exception as e:
        print(f"✗ SyntheticPreferenceCollector test failed: {e}")
        traceback.print_exc()
        return False

def test_integration():
    """Test that all components work together."""
    print("\nTesting integration...")
    
    try:
        import gymnasium as gym
        import gymnasium_robotics
        from danger_zone_wrapper import DangerZoneWrapper
        from aggregated_reward_model import AggregatedRewardModel
        from synthetic_preference_collector import SyntheticPreferenceCollector
        
        # Register environments
        gym.register_envs(gymnasium_robotics)
        
        # Try different environment versions
        env_names = ["FetchPush-v3", "FetchPush-v2", "FetchPush-v1"]
        env = None
        
        for env_name in env_names:
            try:
                env = gym.make(env_name)
                print(f"✓ Using {env_name} for integration test")
                break
            except Exception:
                continue
        
        if env is None:
            print("❌ Could not create environment for integration test")
            return False
        
        # Setup
        env = DangerZoneWrapper(env, danger_penalty=-10.0)
        
        # Create components
        state_dim = env.observation_space['observation'].shape[0]
        reward_model = AggregatedRewardModel(state_dim=state_dim)
        preference_collector = SyntheticPreferenceCollector(env)
        
        print(f"✓ Integration setup successful, state_dim={state_dim}")
        
        # Collect trajectories
        trajectories = []
        for _ in range(2):
            trajectory = []
            obs, _ = env.reset()
            
            for step in range(5):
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
        
        # Collect preferences
        trajectory_pairs, preferences = preference_collector.collect_preferences(trajectories, num_preferences=3)
        
        # Train reward model
        if len(trajectory_pairs) > 0:
            reward_model.train_on_preferences(trajectory_pairs, preferences, epochs=5)
            print("✓ Reward model training successful")
        
        env.close()
        return True
        
    except Exception as e:
        print(f"✗ Integration test failed: {e}")
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    print("Running PbRL implementation tests...\n")
    
    tests = [
        ("Imports", test_imports),
        ("DangerZoneWrapper", test_danger_zone_wrapper),
        ("AggregatedRewardModel", test_reward_model),
        ("SyntheticPreferenceCollector", test_preference_collector),
        ("Integration", test_integration)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"✗ {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "="*50)
    print("TEST SUMMARY")
    print("="*50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{test_name:30} {status}")
        if result:
            passed += 1
    
    print(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! The implementation is ready to use.")
        return 0
    else:
        print("❌ Some tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main()) 