import gymnasium as gym
import gymnasium_robotics
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import time

from pbrl_agent import PbRLAgent
from preference_learning import PreferenceLearner, SyntheticPreferenceOracle, LinearPreferenceModel

def demo_basic_pbrl():
    """Demo of basic PbRL functionality"""
    print("=== PbRL Demo on FetchPush-v3 ===")
    
    # Setup environment
    gym.register_envs(gymnasium_robotics)
    env = gym.make("FetchPush-v3", render_mode="human")
    
    # Get dimensions
    state_dim = env.observation_space['observation'].shape[0]
    action_dim = env.action_space.shape[0]
    
    print(f"State dimension: {state_dim}")
    print(f"Action dimension: {action_dim}")
    
    # Initialize components
    agent = PbRLAgent(state_dim, action_dim)
    preference_learner = PreferenceLearner(state_dim, action_dim)
    linear_pref_model = LinearPreferenceModel()
    oracle = SyntheticPreferenceOracle(noise_level=0.1)
    
    # Collect some initial trajectories
    print("\n1. Collecting initial trajectories...")
    trajectories = []
    for i in range(5):
        print(f"Collecting trajectory {i+1}/5")
        trajectory = agent.collect_trajectory(env, max_steps=50)
        trajectories.append(trajectory)
        print(f"  Length: {len(trajectory)}, Total reward: {sum(step['reward'] for step in trajectory):.3f}")
    
    # Show trajectory comparison
    print("\n2. Comparing trajectories...")
    for i in range(3):
        idx_a, idx_b = np.random.choice(len(trajectories), 2, replace=False)
        traj_a = trajectories[idx_a]
        traj_b = trajectories[idx_b]
        
        reward_a = sum(step['reward'] for step in traj_a)
        reward_b = sum(step['reward'] for step in traj_b)
        
        preference = oracle.get_preference(traj_a, traj_b)
        
        print(f"Trajectory {idx_a} vs {idx_b}:")
        print(f"  A: length={len(traj_a)}, reward={reward_a:.3f}")
        print(f"  B: length={len(traj_b)}, reward={reward_b:.3f}")
        print(f"  Oracle preference: {'A' if preference == 0 else 'B'}")
        print()
    
    # Train preference learners
    print("3. Training preference learners...")
    for i in range(10):
        idx_a, idx_b = np.random.choice(len(trajectories), 2, replace=False)
        traj_a = trajectories[idx_a]
        traj_b = trajectories[idx_b]
        preference = oracle.get_preference(traj_a, traj_b)
        preference_learner.add_preference(traj_a, traj_b, preference)
        linear_pref_model.add_preference(traj_a, traj_b, preference)
    
    print("\n[Neural Network Preference Model]")
    preference_learner.train_reward_network(epochs=50)
    
    print("\n[Linear Preference Model]")
    linear_pref_model.train(epochs=50)
    print("Learned weights (reward, -length, -mean_action_mag, -mean_gripper_obj_dist):")
    print(linear_pref_model.get_weights())
    
    # Test learned preferences
    print("\n4. Testing learned preferences...")
    correct_nn = 0
    correct_linear = 0
    total = 0
    
    for _ in range(20):
        idx_a, idx_b = np.random.choice(len(trajectories), 2, replace=False)
        traj_a = trajectories[idx_a]
        traj_b = trajectories[idx_b]
        
        oracle_pref = oracle.get_preference(traj_a, traj_b)
        learned_prob_nn = preference_learner.compare_trajectories(traj_a, traj_b)
        learned_pref_nn = 0 if learned_prob_nn > 0.5 else 1
        learned_prob_linear = linear_pref_model.compare(traj_a, traj_b)
        learned_pref_linear = 0 if learned_prob_linear > 0.5 else 1
        
        if oracle_pref == learned_pref_nn:
            correct_nn += 1
        if oracle_pref == learned_pref_linear:
            correct_linear += 1
        total += 1
    
    accuracy_nn = correct_nn / total
    accuracy_linear = correct_linear / total
    print(f"Neural preference learning accuracy: {accuracy_nn:.3f}")
    print(f"Linear preference learning accuracy: {accuracy_linear:.3f}")
    
    # Visualize preferences
    print("\n5. Visualizing preferences (Neural Network)...")
    preference_learner.visualize_preferences()
    
    env.close()
    return agent, preference_learner, linear_pref_model

def demo_interactive_preferences():
    """Demo with simulated preference elicitation (no user input)."""
    print("=== Simulated Preference Demo ===")
    
    # Setup
    gym.register_envs(gymnasium_robotics)
    env = gym.make("FetchPush-v3", render_mode="human")
    
    state_dim = env.observation_space['observation'].shape[0]
    action_dim = env.action_space.shape[0]
    
    agent = PbRLAgent(state_dim, action_dim)
    preference_learner = PreferenceLearner(state_dim, action_dim)
    linear_pref_model = LinearPreferenceModel()
    oracle = SyntheticPreferenceOracle(noise_level=0.1)
    
    # Collect trajectories
    print("Collecting trajectories for comparison...")
    trajectories = []
    for i in range(6):
        print(f"Collecting trajectory {i+1}/6")
        trajectory = agent.collect_trajectory(env, max_steps=30)
        trajectories.append(trajectory)
        time.sleep(1)  # Pause to show trajectory
    
    # Simulated preference elicitation
    print("\nNow the oracle will provide preferences between trajectory pairs.")
    
    for i in range(3):
        idx_a, idx_b = np.random.choice(len(trajectories), 2, replace=False)
        traj_a = trajectories[idx_a]
        traj_b = trajectories[idx_b]
        
        print(f"\nPair {i+1}: Trajectory {idx_a} vs Trajectory {idx_b}")
        
        # Show trajectory A
        print("Showing Trajectory A...")
        env.reset()
        for step in traj_a:
            env.step(step['action'])
            env.render()
            time.sleep(0.1)
        
        time.sleep(1)
        
        # Show trajectory B
        print("Showing Trajectory B...")
        env.reset()
        for step in traj_b:
            env.step(step['action'])
            env.render()
            time.sleep(0.1)
        
        # Simulate preference
        preference = oracle.get_preference(traj_a, traj_b)
        print(f"Oracle preferred: {'A' if preference == 0 else 'B'}")
        
        # Add preference
        preference_learner.add_preference(traj_a, traj_b, preference)
        linear_pref_model.add_preference(traj_a, traj_b, preference)
    
    # Train on simulated preferences
    print("\nTraining preference learner on simulated preferences...")
    print("[Neural Network Preference Model]")
    preference_learner.train_reward_network(epochs=100)
    print("[Linear Preference Model]")
    linear_pref_model.train(epochs=100)
    print("Learned weights (reward, -length, -mean_action_mag, -mean_gripper_obj_dist):")
    print(linear_pref_model.get_weights())
    
    # Show results
    print("\nPreference learning results:")
    correct_nn = 0
    correct_linear = 0
    total = 0
    for _ in range(10):
        idx_a, idx_b = np.random.choice(len(trajectories), 2, replace=False)
        traj_a = trajectories[idx_a]
        traj_b = trajectories[idx_b]
        oracle_pref = oracle.get_preference(traj_a, traj_b)
        learned_prob_nn = preference_learner.compare_trajectories(traj_a, traj_b)
        learned_pref_nn = 0 if learned_prob_nn > 0.5 else 1
        learned_prob_linear = linear_pref_model.compare(traj_a, traj_b)
        learned_pref_linear = 0 if learned_prob_linear > 0.5 else 1
        if oracle_pref == learned_pref_nn:
            correct_nn += 1
        if oracle_pref == learned_pref_linear:
            correct_linear += 1
        total += 1
    accuracy_nn = correct_nn / total
    accuracy_linear = correct_linear / total
    print(f"Neural preference learning accuracy: {accuracy_nn:.3f}")
    print(f"Linear preference learning accuracy: {accuracy_linear:.3f}")
    
    print("\nVisualizing preferences (Neural Network)...")
    preference_learner.visualize_preferences()
    
    env.close()

def demo_learning_progress():
    """Demo showing learning progress over time"""
    print("=== Learning Progress Demo ===")
    
    # Setup
    gym.register_envs(gymnasium_robotics)
    env = gym.make("FetchPush-v3", render_mode=None)  # No rendering for speed
    
    state_dim = env.observation_space['observation'].shape[0]
    action_dim = env.action_space.shape[0]
    
    agent = PbRLAgent(state_dim, action_dim)
    preference_learner = PreferenceLearner(state_dim, action_dim)
    linear_pref_model = LinearPreferenceModel()
    oracle = SyntheticPreferenceOracle(noise_level=0.1)
    
    # Training progress tracking
    accuracies_nn = []
    accuracies_linear = []
    rewards = []
    
    print("Training preference learner over multiple rounds...")
    
    for round_num in range(5):
        print(f"\nRound {round_num + 1}/5")
        
        # Collect new trajectories
        trajectories = []
        for _ in range(10):
            trajectory = agent.collect_trajectory(env, max_steps=50)
            trajectories.append(trajectory)
        
        # Elicit preferences
        for _ in range(15):
            idx_a, idx_b = np.random.choice(len(trajectories), 2, replace=False)
            traj_a = trajectories[idx_a]
            traj_b = trajectories[idx_b]
            preference = oracle.get_preference(traj_a, traj_b)
            preference_learner.add_preference(traj_a, traj_b, preference)
            linear_pref_model.add_preference(traj_a, traj_b, preference)
        
        # Train
        print("[Neural Network Preference Model]")
        preference_learner.train_reward_network(epochs=50)
        print("[Linear Preference Model]")
        linear_pref_model.train(epochs=50)
        print("Learned weights (reward, -length, -mean_action_mag, -mean_gripper_obj_dist):")
        print(linear_pref_model.get_weights())
        
        # Evaluate
        correct_nn = 0
        correct_linear = 0
        total = 0
        round_rewards = []
        
        for _ in range(20):
            # Test preference accuracy
            idx_a, idx_b = np.random.choice(len(trajectories), 2, replace=False)
            traj_a = trajectories[idx_a]
            traj_b = trajectories[idx_b]
            oracle_pref = oracle.get_preference(traj_a, traj_b)
            learned_prob_nn = preference_learner.compare_trajectories(traj_a, traj_b)
            learned_pref_nn = 0 if learned_prob_nn > 0.5 else 1
            learned_prob_linear = linear_pref_model.compare(traj_a, traj_b)
            learned_pref_linear = 0 if learned_prob_linear > 0.5 else 1
            if oracle_pref == learned_pref_nn:
                correct_nn += 1
            if oracle_pref == learned_pref_linear:
                correct_linear += 1
            total += 1
            # Test agent performance
            trajectory = agent.collect_trajectory(env, max_steps=50)
            total_reward = sum(step['reward'] for step in trajectory)
            round_rewards.append(total_reward)
        accuracy_nn = correct_nn / total
        accuracy_linear = correct_linear / total
        mean_reward = np.mean(round_rewards)
        accuracies_nn.append(accuracy_nn)
        accuracies_linear.append(accuracy_linear)
        rewards.append(mean_reward)
        print(f"  Neural preference accuracy: {accuracy_nn:.3f}")
        print(f"  Linear preference accuracy: {accuracy_linear:.3f}")
        print(f"  Mean reward: {mean_reward:.3f}")
    
    # Plot progress
    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    plt.plot(accuracies_nn, 'bo-', label='Neural')
    plt.plot(accuracies_linear, 'ro-', label='Linear')
    plt.title('Preference Learning Accuracy')
    plt.xlabel('Training Round')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 3, 2)
    plt.plot(rewards, 'go-')
    plt.title('Agent Performance')
    plt.xlabel('Training Round')
    plt.ylabel('Mean Reward')
    plt.grid(True)
    
    plt.subplot(1, 3, 3)
    plt.bar(['Neural', 'Linear'], [accuracies_nn[-1], accuracies_linear[-1]])
    plt.title('Final Preference Accuracy')
    plt.ylabel('Accuracy')
    plt.tight_layout()
    plt.show()
    
    env.close()

def main():
    """Main demo function"""
    print("PbRL Demo Menu:")
    print("1. Basic PbRL demo")
    print("2. Interactive preference demo")
    print("3. Learning progress demo")
    print("4. Run all demos")
    
    while True:
        try:
            choice = input("\nEnter your choice (1-4): ")
            if choice == '1':
                demo_basic_pbrl()
                break
            elif choice == '2':
                demo_interactive_preferences()
                break
            elif choice == '3':
                demo_learning_progress()
                break
            elif choice == '4':
                demo_basic_pbrl()
                demo_interactive_preferences()
                demo_learning_progress()
                break
            else:
                print("Please enter a number between 1 and 4")
        except KeyboardInterrupt:
            print("\nDemo interrupted by user")
            break

if __name__ == "__main__":
    main() 