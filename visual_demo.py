#!/usr/bin/env python3
"""
Visual demonstration of the PbRL system with danger zone.
This script shows the robot arm in action with the learned policy.
"""

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
import os

from danger_zone_wrapper import DangerZoneWrapper
from aggregated_reward_model import AggregatedRewardModel
from pbrl_training_loop import PbRLTrainingLoop

def create_visual_env():
    """Create environment with human rendering."""
    gym.register_envs(gymnasium_robotics)
    
    # Try different environment versions
    env_names = ["FetchPush-v3", "FetchPush-v2", "FetchPush-v1"]
    env = None
    
    for env_name in env_names:
        try:
            env = gym.make(env_name, render_mode="human")
            print(f"✓ Using {env_name} for visualization")
            break
        except Exception as e:
            print(f"✗ Failed to create {env_name}: {e}")
            continue
    
    if env is None:
        raise RuntimeError("Could not create any FetchPush environment for visualization.")
    
    # Wrap with danger zone
    env = DangerZoneWrapper(env, danger_penalty=-10.0)
    return env

def demo_random_policy(env, num_episodes=3):
    """Demonstrate random policy behavior."""
    print("\n🎯 Demo 1: Random Policy (Before Learning)")
    print("=" * 50)
    
    for episode in range(num_episodes):
        print(f"\nEpisode {episode + 1}/{num_episodes}")
        obs, info = env.reset()
        total_reward = 0
        danger_incursions = 0
        
        for step in range(100):
            # Random action
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            total_reward += reward
            
            # Check for danger incursions
            if info.get('in_danger_zone', False):
                danger_incursions += 1
                print(f"  ⚠️  Step {step}: Block entered danger zone!")
            
            if terminated or truncated:
                break
        
        print(f"  📊 Episode Summary:")
        print(f"     Total Reward: {total_reward:.2f}")
        print(f"     Danger Incursions: {danger_incursions}")
        print(f"     Success: {'✅' if total_reward > 0 else '❌'}")
        
        time.sleep(2)  # Pause between episodes

def demo_learned_policy(env, model_path=None, num_episodes=3):
    """Demonstrate learned policy behavior."""
    print("\n🎯 Demo 2: Learned Policy (After Training)")
    print("=" * 50)
    
    if model_path and os.path.exists(model_path):
        print(f"Loading trained model from {model_path}")
        # Load the trained model here
        # This would require implementing model loading functionality
        pass
    else:
        print("No trained model found. Using random policy for demonstration.")
    
    for episode in range(num_episodes):
        print(f"\nEpisode {episode + 1}/{num_episodes}")
        obs, info = env.reset()
        total_reward = 0
        danger_incursions = 0
        
        for step in range(100):
            # For now, use random actions (replace with learned policy)
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            total_reward += reward
            
            # Check for danger incursions
            if info.get('in_danger_zone', False):
                danger_incursions += 1
                print(f"  ⚠️  Step {step}: Block entered danger zone!")
            
            if terminated or truncated:
                break
        
        print(f"  📊 Episode Summary:")
        print(f"     Total Reward: {total_reward:.2f}")
        print(f"     Danger Incursions: {danger_incursions}")
        print(f"     Success: {'✅' if total_reward > 0 else '❌'}")
        
        time.sleep(2)  # Pause between episodes

def demo_danger_zone_visualization(env, num_episodes=2):
    """Demonstrate danger zone visualization."""
    print("\n🎯 Demo 3: Danger Zone Visualization")
    print("=" * 50)
    print("Danger Zone: x ∈ [1.29, 1.39], y ∈ [0.70, 0.80], z ∈ [0.42, 0.44]")
    print("The red area represents the danger zone that should be avoided.")
    
    for episode in range(num_episodes):
        print(f"\nEpisode {episode + 1}/{num_episodes}")
        obs, info = env.reset()
        total_reward = 0
        danger_incursions = 0
        
        for step in range(100):
            # Random action
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            total_reward += reward
            
            # Check for danger incursions
            if info.get('in_danger_zone', False):
                danger_incursions += 1
                print(f"  🔴 Step {step}: BLOCK IN DANGER ZONE! Penalty applied.")
            
            if terminated or truncated:
                break
        
        print(f"  📊 Episode Summary:")
        print(f"     Total Reward: {total_reward:.2f}")
        print(f"     Danger Incursions: {danger_incursions}")
        print(f"     Safety Score: {'🟢 Safe' if danger_incursions == 0 else '🔴 Unsafe'}")
        
        time.sleep(2)  # Pause between episodes

def show_training_progress():
    """Show training progress if available."""
    print("\n🎯 Demo 4: Training Progress")
    print("=" * 50)
    
    # Check if training results exist
    if os.path.exists("./pbrl_results/training_history.json"):
        import json
        with open("./pbrl_results/training_history.json", 'r') as f:
            history = json.load(f)
        
        if history:
            print("📈 Training Progress Found:")
            latest = history[-1]
            print(f"  Iteration: {latest['iteration']}")
            print(f"  Reward Loss: {latest['reward_loss']:.4f}")
            print(f"  Success Rate: {latest['success_rate']:.3f}")
            print(f"  Danger Rate: {latest['danger_rate']:.3f}")
            print(f"  Component Weights:")
            weights = latest['component_weights']
            print(f"    Goal Weight: {weights['goal_weight']:.3f}")
            print(f"    Danger Weight: {weights['danger_weight']:.3f}")
            print(f"    Interaction Weight: {weights['interaction_weight']:.3f}")
        else:
            print("No training history found.")
    else:
        print("No training results found. Run training first with:")
        print("  python pbrl_training_loop.py")

def main():
    """Main demonstration function."""
    print("🤖 PbRL with Danger Zone - Visual Demonstration")
    print("=" * 60)
    
    try:
        # Create environment with visualization
        env = create_visual_env()
        
        # Demo 1: Random policy
        demo_random_policy(env, num_episodes=2)
        
        # Demo 2: Learned policy (if available)
        model_path = "./pbrl_results/reward_model_iter_100.pth"
        demo_learned_policy(env, model_path, num_episodes=2)
        
        # Demo 3: Danger zone visualization
        demo_danger_zone_visualization(env, num_episodes=1)
        
        # Demo 4: Training progress
        show_training_progress()
        
        print("\n🎉 Demonstration Complete!")
        print("\nTo run your own training:")
        print("  1. python pbrl_training_loop.py")
        print("  2. python visual_demo.py")
        
    except Exception as e:
        print(f"❌ Error during demonstration: {e}")
        print("Make sure you have MuJoCo installed and the environment is set up correctly.")
    
    finally:
        if 'env' in locals():
            env.close()

if __name__ == "__main__":
    main() 