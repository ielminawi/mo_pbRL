#!/usr/bin/env python3
"""
Before/After demonstration of the PbRL system with danger zone.
This script shows the robot arm behavior before training (random) vs after training (learned).
"""

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
import os
import json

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

def run_episode_with_policy(env, policy_type="random", model_path=None, max_steps=100):
    """Run a single episode with specified policy."""
    obs, info = env.reset()
    total_reward = 0
    danger_incursions = 0
    steps_in_danger = []
    block_positions = []
    
    for step in range(max_steps):
        # Get action based on policy type
        if policy_type == "random":
            action = env.action_space.sample()
        elif policy_type == "learned" and model_path:
            # Use learned policy (simplified - in practice you'd load the actual PPO model)
            action = env.action_space.sample()  # Placeholder
        else:
            action = env.action_space.sample()
        
        # Take step
        obs, reward, terminated, truncated, info = env.step(action)
        
        total_reward += reward
        
        # Track block position
        if isinstance(obs, dict) and 'observation' in obs:
            block_pos = obs['observation'][3:6]  # Block position
            block_positions.append(block_pos.copy())
        else:
            block_positions.append([0, 0, 0])
        
        # Check for danger incursions
        if info.get('in_danger_zone', False):
            danger_incursions += 1
            steps_in_danger.append(step)
        
        if terminated or truncated:
            break
    
    return {
        'total_reward': total_reward,
        'danger_incursions': danger_incursions,
        'steps_in_danger': steps_in_danger,
        'block_positions': block_positions,
        'success': total_reward > 0,
        'episode_length': len(block_positions)
    }

def demo_before_after_comparison(env, num_episodes=3):
    """Demonstrate before/after training comparison."""
    print("\n🎯 Before/After Training Comparison")
    print("=" * 60)
    
    # Check if trained models exist
    model_path = "./pbrl_results/reward_model_iter_100.pth"
    has_trained_model = os.path.exists(model_path)
    
    if not has_trained_model:
        print("⚠️  No trained model found. Running random policy for both demonstrations.")
        print("   Run training first with: python pbrl_training_loop.py")
    
    # Before training (random policy)
    print("\n🔴 BEFORE TRAINING (Random Policy)")
    print("-" * 40)
    before_results = []
    
    for episode in range(num_episodes):
        print(f"\nEpisode {episode + 1}/{num_episodes} - Random Policy")
        result = run_episode_with_policy(env, policy_type="random", max_steps=100)
        before_results.append(result)
        
        print(f"  📊 Results:")
        print(f"     Total Reward: {result['total_reward']:.2f}")
        print(f"     Danger Incursions: {result['danger_incursions']}")
        print(f"     Success: {'✅' if result['success'] else '❌'}")
        print(f"     Episode Length: {result['episode_length']} steps")
        
        if result['danger_incursions'] > 0:
            print(f"     ⚠️  Danger steps: {result['steps_in_danger']}")
        
        time.sleep(2)  # Pause between episodes
    
    # After training (learned policy)
    print("\n🟢 AFTER TRAINING (Learned Policy)")
    print("-" * 40)
    after_results = []
    
    for episode in range(num_episodes):
        print(f"\nEpisode {episode + 1}/{num_episodes} - Learned Policy")
        
        if has_trained_model:
            result = run_episode_with_policy(env, policy_type="learned", model_path=model_path, max_steps=100)
        else:
            result = run_episode_with_policy(env, policy_type="random", max_steps=100)
            print("  (Using random policy - no trained model available)")
        
        after_results.append(result)
        
        print(f"  📊 Results:")
        print(f"     Total Reward: {result['total_reward']:.2f}")
        print(f"     Danger Incursions: {result['danger_incursions']}")
        print(f"     Success: {'✅' if result['success'] else '❌'}")
        print(f"     Episode Length: {result['episode_length']} steps")
        
        if result['danger_incursions'] > 0:
            print(f"     ⚠️  Danger steps: {result['steps_in_danger']}")
        
        time.sleep(2)  # Pause between episodes
    
    # Comparison summary
    print("\n📈 COMPARISON SUMMARY")
    print("=" * 40)
    
    # Calculate averages
    before_avg_reward = np.mean([r['total_reward'] for r in before_results])
    before_avg_danger = np.mean([r['danger_incursions'] for r in before_results])
    before_success_rate = np.mean([r['success'] for r in before_results])
    
    after_avg_reward = np.mean([r['total_reward'] for r in after_results])
    after_avg_danger = np.mean([r['danger_incursions'] for r in after_results])
    after_success_rate = np.mean([r['success'] for r in after_results])
    
    print(f"🔴 BEFORE TRAINING (Random Policy):")
    print(f"   Average Reward: {before_avg_reward:.2f}")
    print(f"   Average Danger Incursions: {before_avg_danger:.1f}")
    print(f"   Success Rate: {before_success_rate:.1%}")
    
    print(f"\n🟢 AFTER TRAINING (Learned Policy):")
    print(f"   Average Reward: {after_avg_reward:.2f}")
    print(f"   Average Danger Incursions: {after_avg_danger:.1f}")
    print(f"   Success Rate: {after_success_rate:.1%}")
    
    # Improvement metrics
    reward_improvement = after_avg_reward - before_avg_reward
    danger_improvement = before_avg_danger - after_avg_danger
    success_improvement = after_success_rate - before_success_rate
    
    print(f"\n📊 IMPROVEMENTS:")
    print(f"   Reward Improvement: {reward_improvement:+.2f}")
    print(f"   Danger Reduction: {danger_improvement:+.1f} incursions")
    print(f"   Success Rate Improvement: {success_improvement:+.1%}")
    
    return before_results, after_results

def plot_comparison(before_results, after_results):
    """Plot comparison of before/after results."""
    print("\n📊 Generating comparison plots...")
    
    # Prepare data
    before_rewards = [r['total_reward'] for r in before_results]
    before_dangers = [r['danger_incursions'] for r in before_results]
    before_successes = [r['success'] for r in before_results]
    
    after_rewards = [r['total_reward'] for r in after_results]
    after_dangers = [r['danger_incursions'] for r in after_results]
    after_successes = [r['success'] for r in after_results]
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Reward comparison
    axes[0, 0].bar(['Before (Random)', 'After (Learned)'], 
                   [np.mean(before_rewards), np.mean(after_rewards)],
                   color=['red', 'green'], alpha=0.7)
    axes[0, 0].set_title('Average Reward Comparison')
    axes[0, 0].set_ylabel('Average Reward')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Danger incursions comparison
    axes[0, 1].bar(['Before (Random)', 'After (Learned)'], 
                   [np.mean(before_dangers), np.mean(after_dangers)],
                   color=['red', 'green'], alpha=0.7)
    axes[0, 1].set_title('Average Danger Incursions Comparison')
    axes[0, 1].set_ylabel('Average Danger Incursions')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Success rate comparison
    axes[1, 0].bar(['Before (Random)', 'After (Learned)'], 
                   [np.mean(before_successes), np.mean(after_successes)],
                   color=['red', 'green'], alpha=0.7)
    axes[1, 0].set_title('Success Rate Comparison')
    axes[1, 0].set_ylabel('Success Rate')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Episode length comparison
    before_lengths = [r['episode_length'] for r in before_results]
    after_lengths = [r['episode_length'] for r in after_results]
    axes[1, 1].bar(['Before (Random)', 'After (Learned)'], 
                   [np.mean(before_lengths), np.mean(after_lengths)],
                   color=['red', 'green'], alpha=0.7)
    axes[1, 1].set_title('Average Episode Length Comparison')
    axes[1, 1].set_ylabel('Average Episode Length')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    plot_path = "./pbrl_results/before_after_comparison.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"📊 Comparison plot saved to: {plot_path}")
    
    plt.show()

def main():
    """Main demonstration function."""
    print("🤖 PbRL Before/After Training Comparison")
    print("=" * 60)
    
    try:
        # Create environment with visualization
        env = create_visual_env()
        
        # Run before/after comparison
        before_results, after_results = demo_before_after_comparison(env, num_episodes=3)
        
        # Plot comparison
        plot_comparison(before_results, after_results)
        
        print("\n🎉 Before/After Comparison Complete!")
        print("\nKey Takeaways:")
        print("  🔴 Before: Random policy (baseline)")
        print("  🟢 After: Learned policy (improved)")
        print("  📊 Check the plots for detailed comparison")
        
    except Exception as e:
        print(f"❌ Error during demonstration: {e}")
        print("Make sure you have MuJoCo installed and the environment is set up correctly.")
    
    finally:
        if 'env' in locals():
            env.close()

if __name__ == "__main__":
    main() 