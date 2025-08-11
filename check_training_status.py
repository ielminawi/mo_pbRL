#!/usr/bin/env python3
"""
Check training status and show current progress.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt

def check_training_status():
    """Check the current training status."""
    print("🔍 Checking Training Status...")
    print("=" * 40)
    
    # Check if training directory exists
    if not os.path.exists("./pbrl_results"):
        print("❌ No training results found.")
        print("   Run training first with: python pbrl_training_loop.py")
        return
    
    # Check training history
    history_path = "./pbrl_results/training_history.json"
    if os.path.exists(history_path):
        with open(history_path, 'r') as f:
            history = json.load(f)
        
        if history:
            latest = history[-1]
            print(f"✅ Training Progress Found:")
            print(f"   Total Iterations: {len(history)}")
            print(f"   Latest Iteration: {latest['iteration']}")
            print(f"   Latest Reward Loss: {latest['reward_loss']:.4f}")
            print(f"   Latest Success Rate: {latest['success_rate']:.3f}")
            print(f"   Latest Danger Rate: {latest['danger_rate']:.3f}")
            
            # Show component weights
            weights = latest['component_weights']
            print(f"   Component Weights:")
            print(f"     Goal Weight: {weights['goal_weight']:.3f}")
            print(f"     Danger Weight: {weights['danger_weight']:.3f}")
            print(f"     Interaction Weight: {weights['interaction_weight']:.3f}")
            
            # Show progress over time
            if len(history) > 1:
                print(f"\n📈 Progress Summary:")
                first = history[0]
                improvement_reward = latest['reward_loss'] - first['reward_loss']
                improvement_success = latest['success_rate'] - first['success_rate']
                improvement_danger = first['danger_rate'] - latest['danger_rate']
                
                print(f"   Reward Loss Change: {improvement_reward:+.4f}")
                print(f"   Success Rate Change: {improvement_success:+.3f}")
                print(f"   Danger Rate Change: {improvement_danger:+.3f}")
        else:
            print("⚠️  Training history is empty.")
    else:
        print("⚠️  No training history found.")
    
    # Check for saved models
    print(f"\n💾 Saved Models:")
    model_files = []
    for file in os.listdir("./pbrl_results"):
        if file.startswith("reward_model_iter_") and file.endswith(".pth"):
            model_files.append(file)
        elif file.startswith("ppo_agent_iter_"):
            model_files.append(file)
    
    if model_files:
        print(f"   Found {len(model_files)} model files:")
        for file in sorted(model_files):
            print(f"     {file}")
    else:
        print("   No model files found.")
    
    # Check for trajectories
    trajectories_path = "./pbrl_results/trajectories.npz"
    if os.path.exists(trajectories_path):
        try:
            data = np.load(trajectories_path, allow_pickle=True)
            num_trajectories = len(data['trajectories'])
            num_preferences = len(data['preferences'])
            print(f"\n📊 Training Data:")
            print(f"   Trajectories: {num_trajectories}")
            print(f"   Preferences: {num_preferences}")
        except Exception as e:
            print(f"   Could not load training data: {e}")
    else:
        print(f"\n📊 Training Data: None found")

def plot_training_progress():
    """Plot training progress if available."""
    history_path = "./pbrl_results/training_history.json"
    if not os.path.exists(history_path):
        print("No training history to plot.")
        return
    
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    if not history:
        print("No training history to plot.")
        return
    
    # Extract data
    iterations = [h['iteration'] for h in history]
    reward_losses = [h['reward_loss'] for h in history]
    success_rates = [h['success_rate'] for h in history]
    danger_rates = [h['danger_rate'] for h in history]
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot reward loss
    axes[0, 0].plot(iterations, reward_losses, 'b-', linewidth=2)
    axes[0, 0].set_title('Reward Model Loss')
    axes[0, 0].set_xlabel('Iteration')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot success rate
    axes[0, 1].plot(iterations, success_rates, 'g-', linewidth=2)
    axes[0, 1].set_title('Success Rate')
    axes[0, 1].set_xlabel('Iteration')
    axes[0, 1].set_ylabel('Success Rate')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot danger rate
    axes[1, 0].plot(iterations, danger_rates, 'r-', linewidth=2)
    axes[1, 0].set_title('Danger Zone Incursion Rate')
    axes[1, 0].set_xlabel('Iteration')
    axes[1, 0].set_ylabel('Danger Rate')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot component weights
    goal_weights = [h['component_weights']['goal_weight'] for h in history]
    danger_weights = [h['component_weights']['danger_weight'] for h in history]
    interaction_weights = [h['component_weights']['interaction_weight'] for h in history]
    
    axes[1, 1].plot(iterations, goal_weights, 'b-', label='Goal Weight', linewidth=2)
    axes[1, 1].plot(iterations, danger_weights, 'r-', label='Danger Weight', linewidth=2)
    axes[1, 1].plot(iterations, interaction_weights, 'g-', label='Interaction Weight', linewidth=2)
    axes[1, 1].set_title('Component Weights')
    axes[1, 1].set_xlabel('Iteration')
    axes[1, 1].set_ylabel('Weight')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    plot_path = "./pbrl_results/training_progress.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"📊 Training progress plot saved to: {plot_path}")
    
    plt.show()

def main():
    """Main function."""
    print("🤖 PbRL Training Status Checker")
    print("=" * 40)
    
    # Check status
    check_training_status()
    
    # Plot progress if available
    print(f"\n📊 Plotting training progress...")
    plot_training_progress()
    
    print(f"\n🎯 Next Steps:")
    print(f"  1. Continue training: python pbrl_training_loop.py --resume")
    print(f"  2. Quick training: python pbrl_training_loop.py --quick")
    print(f"  3. Before/after demo: python before_after_demo.py")
    print(f"  4. Visual demo: python visual_demo.py")

if __name__ == "__main__":
    main() 