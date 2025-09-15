import numpy as np
import torch
import gymnasium as gym
import gymnasium_robotics
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import os
import json
from typing import List, Dict, Any

from danger_zone_wrapper import DangerZoneWrapper
from aggregated_reward_model import AggregatedRewardModel
from synthetic_preference_collector import SyntheticPreferenceCollector


class RewardModelCallback(BaseCallback):
    """Callback for logging reward model training progress."""
    
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.reward_model_losses = []
        self.component_weights = []
    
    def _on_step(self) -> bool:
        return True
    
    def log_reward_model_loss(self, loss):
        self.reward_model_losses.append(loss)
    
    def log_component_weights(self, weights):
        self.component_weights.append(weights)


class PbRLTrainingLoop:
    """
    Main training loop for Preference-based Reinforcement Learning with danger zone.
    """
    
    def __init__(self, 
                 env_name="FetchPush-v1",
                 state_dim=25,  # Adjust based on actual observation space
                 hidden_dim=256,
                 learning_rate=1e-3,
                 gamma=0.99,
                 danger_penalty=-10.0,
                 num_envs=4,
                 trajectory_length=50,
                 num_preferences_per_iter=50,
                 reward_model_epochs=100,
                 ppo_steps_per_iter=2048,
                 total_iterations=1000,
                 save_dir="./pbrl_results",
                 resume_training=True):
        
        self.env_name = env_name
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.danger_penalty = danger_penalty
        self.num_envs = num_envs
        self.trajectory_length = trajectory_length
        self.num_preferences_per_iter = num_preferences_per_iter
        self.reward_model_epochs = reward_model_epochs
        self.ppo_steps_per_iter = ppo_steps_per_iter
        self.total_iterations = total_iterations
        self.save_dir = save_dir
        self.resume_training = resume_training
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Initialize components
        self._setup_environment()
        self._setup_reward_model()
        self._setup_preference_collector()
        self._setup_ppo_agent()
        
        # Training data
        self.trajectories = []
        self.trajectory_pairs = []
        self.preferences = []
        self.training_history = []
        
        # Load existing training data if resuming
        if self.resume_training:
            self._load_existing_training_data()
        
        # Callback for logging
        self.callback = RewardModelCallback()
    
    def _setup_environment(self):
        """Setup the environment with danger zone wrapper."""
        def make_env():
            # Try different environment versions
            env_names = ["FetchPush-v3", "FetchPush-v2", "FetchPush-v1"]
            env = None
            
            for env_name in env_names:
                try:
                    env = gym.make(env_name)
                    print(f"✓ Using {env_name} for training")
                    break
                except Exception as e:
                    print(f"✗ Failed to create {env_name}: {e}")
                    continue
            
            if env is None:
                raise RuntimeError("Could not create any FetchPush environment. Please install mujoco-py or use a different environment.")
            
            env = DangerZoneWrapper(env, danger_penalty=self.danger_penalty)
            return env
        
        self.vec_env = make_vec_env(make_env, n_envs=self.num_envs)
        self.vec_env = VecNormalize(self.vec_env, norm_obs=True, norm_reward=False)
        
        # Get actual state dimension
        obs = self.vec_env.reset()
        if isinstance(obs, dict):
            self.state_dim = obs['observation'].shape[-1]
        else:
            self.state_dim = obs.shape[-1]
    
    def _setup_reward_model(self):
        """Setup the aggregated reward model."""
        self.reward_model = AggregatedRewardModel(
            state_dim=self.state_dim,
            hidden_dim=self.hidden_dim,
            learning_rate=self.learning_rate
        )
    
    def _setup_preference_collector(self):
        """Setup the synthetic preference collector."""
        # Create a single environment for preference collection
        env_names = ["FetchPush-v3", "FetchPush-v2", "FetchPush-v1"]
        env = None
        
        for env_name in env_names:
            try:
                env = gym.make(env_name)
                print(f"✓ Using {env_name} for preference collection")
                break
            except Exception:
                continue
        
        if env is None:
            raise RuntimeError("Could not create any FetchPush environment for preference collection.")
        
        env = DangerZoneWrapper(env, danger_penalty=self.danger_penalty)
        self.preference_collector = SyntheticPreferenceCollector(env)
    
    def _setup_ppo_agent(self):
        """Setup the PPO agent."""
        # Check if observation space is dict
        if hasattr(self.vec_env.observation_space, 'spaces'):
            # Dict observation space - use MultiInputPolicy
            policy = "MultiInputPolicy"
        else:
            # Box observation space - use MlpPolicy
            policy = "MlpPolicy"
        
        print(f"Using {policy} for observation space: {type(self.vec_env.observation_space)}")
        
        self.ppo_agent = PPO(
            policy,
            self.vec_env,
            learning_rate=3e-4,
            n_steps=self.ppo_steps_per_iter,
            batch_size=64,
            n_epochs=10,
            gamma=self.gamma,
            verbose=1
        )
    
    def collect_trajectories(self, num_trajectories=10):
        """Collect trajectories using the current policy."""
        trajectories = []
        
        for _ in range(num_trajectories):
            trajectory = []
            obs = self.vec_env.reset()
            
            for step in range(self.trajectory_length):
                # Get action from PPO agent
                action, _ = self.ppo_agent.predict(obs, deterministic=False)
                
                # Take step in environment
                next_obs, reward, done, info = self.vec_env.step(action)
                
                # Store step information - handle dict observations
                if isinstance(obs, dict):
                    # Single environment case
                    state = obs['observation']
                    next_state = next_obs['observation']
                    step_reward = reward
                    step_done = done
                    step_info = info
                else:
                    # Vectorized environment case
                    state = obs[0]['observation'] if isinstance(obs[0], dict) else obs[0]
                    next_state = next_obs[0]['observation'] if isinstance(next_obs[0], dict) else next_obs[0]
                    step_reward = reward[0] if isinstance(reward, (list, np.ndarray)) else reward
                    step_done = done[0] if isinstance(done, (list, np.ndarray)) else done
                    step_info = info[0] if isinstance(info, list) else info
                
                step_info_dict = {
                    'state': state,
                    'action': action[0] if isinstance(action, (list, np.ndarray)) else action,
                    'reward': step_reward,
                    'next_state': next_state,
                    'done': step_done,
                    'info': step_info
                }
                trajectory.append(step_info_dict)
                
                obs = next_obs
                
                # Check if episode is done - handle numpy arrays
                if isinstance(step_done, np.ndarray):
                    if step_done.any():
                        break
                elif step_done:
                    break
            
            trajectories.append(trajectory)
        
        return trajectories
    
    def collect_preferences(self, trajectories):
        """Collect synthetic preferences from trajectories with threshold filtering."""
        result = self.preference_collector.collect_preferences(
            trajectories, 
            num_preferences=self.num_preferences_per_iter
        )
        
        # Handle both old and new return formats for backward compatibility
        if len(result) == 2:
            # Old format: (trajectory_pairs, preferences)
            trajectory_pairs, preferences = result
            reward_diffs = None
            threshold_met = None
        elif len(result) == 4:
            # New format: (trajectory_pairs, preferences, reward_diffs, threshold_met)
            trajectory_pairs, preferences, reward_diffs, threshold_met = result
        else:
            raise ValueError(f"Unexpected return format from collect_preferences: {len(result)} items")
        
        return trajectory_pairs, preferences, reward_diffs, threshold_met
    
    def train_reward_model(self, trajectory_pairs, preferences):
        """Train the reward model on preference data."""
        if len(trajectory_pairs) == 0:
            return 0.0
        
        # Train the reward model
        self.reward_model.train_on_preferences(
            trajectory_pairs, 
            preferences, 
            epochs=self.reward_model_epochs
        )
        
        # Compute average loss for logging
        total_loss = 0.0
        for traj_a, traj_b in trajectory_pairs:
            reward_a = self.reward_model.compute_trajectory_reward_grad(traj_a)
            reward_b = self.reward_model.compute_trajectory_reward_grad(traj_b)
            
            # This is a simplified loss computation for logging
            total_loss += abs(reward_a.item() - reward_b.item())
        
        return total_loss / len(trajectory_pairs)
    
    def evaluate_policy(self, num_episodes=10):
        """Evaluate the current policy."""
        success_count = 0
        danger_incursions = 0
        total_steps = 0
        
        for _ in range(num_episodes):
            obs = self.vec_env.reset()
            episode_steps = 0
            episode_danger_incursions = 0
            
            while True:
                action, _ = self.ppo_agent.predict(obs, deterministic=True)
                obs, reward, done, info = self.vec_env.step(action)
                
                episode_steps += 1
                
                # Check for danger incursions - handle vectorized environment
                if isinstance(info, list):
                    for i in info:
                        if isinstance(i, dict) and 'danger_incursions' in i:
                            episode_danger_incursions += i['danger_incursions']
                elif isinstance(info, dict) and 'danger_incursions' in info:
                    episode_danger_incursions += info['danger_incursions']
                
                # Check if episode is done
                if isinstance(done, (list, np.ndarray)):
                    episode_done = done[0] if isinstance(done, np.ndarray) else done[0]
                    episode_reward = reward[0] if isinstance(reward, (list, np.ndarray)) else reward
                else:
                    episode_done = done
                    episode_reward = reward
                
                if isinstance(episode_done, np.ndarray):
                    episode_done = episode_done.any()
                
                if episode_done:
                    # Check if episode was successful
                    if episode_reward > 0:
                        success_count += 1
                    break
            
            danger_incursions += episode_danger_incursions
            total_steps += episode_steps
        
        success_rate = success_count / num_episodes
        danger_rate = danger_incursions / max(1, total_steps)
        
        return {
            'success_rate': success_rate,
            'danger_rate': danger_rate,
            'average_steps': total_steps / num_episodes
        }
    
    def get_current_iteration(self):
        """Get the current iteration number based on existing training history."""
        if self.training_history:
            return max([h['iteration'] for h in self.training_history]) + 1
        return 0

    def train(self):
        """Main training loop."""
        print("Starting PbRL training...")
        
        # Get starting iteration
        start_iteration = self.get_current_iteration()
        print(f"🔄 Starting from iteration {start_iteration}")
        
        for iteration in range(start_iteration, self.total_iterations):
            print(f"\n--- Iteration {iteration}/{self.total_iterations} ---")
            
            # 1. Collect trajectories
            trajectories = self.collect_trajectories(num_trajectories=20)
            self.trajectories.extend(trajectories)
            
            # 2. Collect preferences
            result = self.collect_preferences(trajectories)
            trajectory_pairs, preferences = result[0], result[1]
            reward_diffs = result[2] if len(result) > 2 else None
            threshold_met = result[3] if len(result) > 3 else None
            self.trajectory_pairs.extend(trajectory_pairs)
            self.preferences.extend(preferences)
            
            # 3. Train reward model
            reward_loss = self.train_reward_model(trajectory_pairs, preferences)
            
            # 4. Update PPO agent (this is a simplified version)
            # In practice, you'd want to modify the environment to use the learned reward
            self.ppo_agent.learn(total_timesteps=self.ppo_steps_per_iter)
            
            # 5. Evaluate policy
            if iteration % 10 == 0:
                eval_results = self.evaluate_policy()
                
                # Log results
                iteration_results = {
                    'iteration': iteration,
                    'reward_loss': reward_loss,
                    'success_rate': eval_results['success_rate'],
                    'danger_rate': eval_results['danger_rate'],
                    'average_steps': eval_results['average_steps'],
                    'component_weights': self.reward_model.get_component_weights()
                }
                
                # Add threshold statistics if available
                if reward_diffs is not None and threshold_met is not None:
                    iteration_results.update({
                        'avg_reward_diff': np.mean(reward_diffs),
                        'threshold_compliance': np.mean(threshold_met),
                        'min_reward_diff': np.min(reward_diffs),
                        'max_reward_diff': np.max(reward_diffs)
                    })
                
                self.training_history.append(iteration_results)
                
                print(f"Iteration {iteration}:")
                print(f"  Reward Loss: {reward_loss:.4f}")
                print(f"  Success Rate: {eval_results['success_rate']:.3f}")
                print(f"  Danger Rate: {eval_results['danger_rate']:.3f}")
                print(f"  Component Weights: {self.reward_model.get_component_weights()}")
                
                # Print threshold statistics if available
                if reward_diffs is not None and threshold_met is not None:
                    print(f"  Avg Reward Diff: {np.mean(reward_diffs):.4f}")
                    print(f"  Threshold Compliance: {np.mean(threshold_met):.2%}")
                    print(f"  Reward Diff Range: [{np.min(reward_diffs):.4f}, {np.max(reward_diffs):.4f}]")
            
            # 6. Save models periodically
            if iteration % 100 == 0:
                self.save_models(iteration)
        
        # Final save
        self.save_models(self.total_iterations)
        self.save_training_history()
    
    def save_models(self, iteration):
        """Save the trained models and training data."""
        # Save reward model
        reward_model_path = os.path.join(self.save_dir, f"reward_model_iter_{iteration}.pth")
        self.reward_model.save_model(reward_model_path)
        
        # Save PPO agent
        ppo_model_path = os.path.join(self.save_dir, f"ppo_agent_iter_{iteration}")
        self.ppo_agent.save(ppo_model_path)
        
        # Save trajectories and preferences
        trajectories_path = os.path.join(self.save_dir, "trajectories.npz")
        np.savez(trajectories_path, 
                 trajectories=np.array(self.trajectories, dtype=object),
                 trajectory_pairs=np.array(self.trajectory_pairs, dtype=object),
                 preferences=np.array(self.preferences, dtype=object))
        
        print(f"💾 Saved models and training data for iteration {iteration}")
    
    def save_training_history(self):
        """Save training history to file."""
        history_path = os.path.join(self.save_dir, "training_history.json")
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)
    
    def plot_training_results(self):
        """Plot training results."""
        if not self.training_history:
            print("No training history to plot.")
            return
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Extract data
        iterations = [h['iteration'] for h in self.training_history]
        reward_losses = [h['reward_loss'] for h in self.training_history]
        success_rates = [h['success_rate'] for h in self.training_history]
        danger_rates = [h['danger_rate'] for h in self.training_history]
        
        # Plot reward loss
        axes[0, 0].plot(iterations, reward_losses)
        axes[0, 0].set_title('Reward Model Loss')
        axes[0, 0].set_xlabel('Iteration')
        axes[0, 0].set_ylabel('Loss')
        
        # Plot success rate
        axes[0, 1].plot(iterations, success_rates)
        axes[0, 1].set_title('Success Rate')
        axes[0, 1].set_xlabel('Iteration')
        axes[0, 1].set_ylabel('Success Rate')
        
        # Plot danger rate
        axes[1, 0].plot(iterations, danger_rates)
        axes[1, 0].set_title('Danger Zone Incursion Rate')
        axes[1, 0].set_xlabel('Iteration')
        axes[1, 0].set_ylabel('Danger Rate')
        
        # Plot component weights
        goal_weights = [h['component_weights']['goal_weight'] for h in self.training_history]
        danger_weights = [h['component_weights']['danger_weight'] for h in self.training_history]
        interaction_weights = [h['component_weights']['interaction_weight'] for h in self.training_history]
        
        axes[1, 1].plot(iterations, goal_weights, label='Goal Weight')
        axes[1, 1].plot(iterations, danger_weights, label='Danger Weight')
        axes[1, 1].plot(iterations, interaction_weights, label='Interaction Weight')
        axes[1, 1].set_title('Component Weights')
        axes[1, 1].set_xlabel('Iteration')
        axes[1, 1].set_ylabel('Weight')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'training_results.png'))
        plt.show()

    def _load_existing_training_data(self):
        """Load existing training data and models for resuming training."""
        print("🔄 Checking for existing training data...")
        
        # Load training history
        history_path = os.path.join(self.save_dir, "training_history.json")
        if os.path.exists(history_path):
            try:
                with open(history_path, 'r') as f:
                    self.training_history = json.load(f)
                print(f"✓ Loaded {len(self.training_history)} previous training iterations")
            except Exception as e:
                print(f"⚠️  Could not load training history: {e}")
                self.training_history = []
        
        # Load latest reward model
        reward_model_path = self._get_latest_model_path("reward_model")
        if reward_model_path and os.path.exists(reward_model_path):
            try:
                self.reward_model.load_model(reward_model_path)
                print(f"✓ Loaded reward model from {reward_model_path}")
            except Exception as e:
                print(f"⚠️  Could not load reward model: {e}")
        
        # Load latest PPO agent
        ppo_model_path = self._get_latest_model_path("ppo_agent")
        if ppo_model_path and os.path.exists(ppo_model_path):
            try:
                self.ppo_agent = PPO.load(ppo_model_path, env=self.vec_env)
                print(f"✓ Loaded PPO agent from {ppo_model_path}")
            except Exception as e:
                print(f"⚠️  Could not load PPO agent: {e}")
        
        # Load existing trajectories and preferences
        trajectories_path = os.path.join(self.save_dir, "trajectories.npz")
        if os.path.exists(trajectories_path):
            try:
                data = np.load(trajectories_path, allow_pickle=True)
                self.trajectories = data['trajectories'].tolist()
                self.trajectory_pairs = data['trajectory_pairs'].tolist()
                self.preferences = data['preferences'].tolist()
                print(f"✓ Loaded {len(self.trajectories)} existing trajectories and {len(self.preferences)} preferences")
            except Exception as e:
                print(f"⚠️  Could not load existing trajectories: {e}")
    
    def _get_latest_model_path(self, model_type):
        """Get the path to the latest saved model."""
        import glob
        
        if model_type == "reward_model":
            pattern = os.path.join(self.save_dir, "reward_model_iter_*.pth")
        elif model_type == "ppo_agent":
            pattern = os.path.join(self.save_dir, "ppo_agent_iter_*")
        else:
            return None
        
        files = glob.glob(pattern)
        if not files:
            return None
        
        # Extract iteration numbers and find the latest
        iterations = []
        for file in files:
            if model_type == "reward_model":
                # Extract number from "reward_model_iter_123.pth"
                try:
                    iteration = int(file.split("_iter_")[1].split(".")[0])
                    iterations.append((iteration, file))
                except:
                    continue
            elif model_type == "ppo_agent":
                # Extract number from "ppo_agent_iter_123"
                try:
                    iteration = int(file.split("_iter_")[1])
                    iterations.append((iteration, file))
                except:
                    continue
        
        if not iterations:
            return None
        
        # Return the latest model
        latest_iteration, latest_file = max(iterations, key=lambda x: x[0])
        return latest_file


def main():
    """Main function to run the training."""
    import argparse
    
    parser = argparse.ArgumentParser(description='PbRL Training with Danger Zone')
    parser.add_argument('--resume', action='store_true', 
                       help='Resume training from the latest checkpoint')
    parser.add_argument('--iterations', type=int, default=1000,
                       help='Total number of training iterations')
    parser.add_argument('--quick', action='store_true',
                       help='Use quick training settings for testing')
    
    args = parser.parse_args()
    
    # Set parameters based on quick mode
    if args.quick:
        print("🚀 Quick training mode enabled")
        training_params = {
            'num_envs': 2,
            'trajectory_length': 25,
            'num_preferences_per_iter': 20,
            'reward_model_epochs': 50,
            'total_iterations': 50,
        }
    else:
        training_params = {
            'num_envs': 4,
            'trajectory_length': 50,
            'num_preferences_per_iter': 50,
            'reward_model_epochs': 100,
            'total_iterations': args.iterations,
        }
    
    # Initialize training loop
    training_loop = PbRLTrainingLoop(
        env_name="FetchPush-v3",
        state_dim=25,  # Will be automatically detected
        hidden_dim=256,
        learning_rate=1e-3,
        gamma=0.99,
        danger_penalty=-10.0,
        save_dir="./pbrl_results",
        resume_training=args.resume,
        **training_params
    )
    
    # Start training
    training_loop.train()
    
    # Plot results
    training_loop.plot_training_results()
    
    print(f"\n🎉 Training complete! Results saved to {training_loop.save_dir}")
    print("To see before/after comparison, run:")
    print("  python before_after_demo.py")


if __name__ == "__main__":
    main() 