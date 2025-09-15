import gymnasium as gym
import gymnasium_robotics
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import pickle
import os

from pbrl_agent import PbRLAgent
from preference_learning import PreferenceLearner, SyntheticPreferenceOracle

class PbRLExperiment:
    """Main experiment class for PbRL on FetchPush"""
    
    def __init__(self, env_name="FetchPush-v3", max_steps=100, num_episodes=1000):
        self.env_name = env_name
        self.max_steps = max_steps
        self.num_episodes = num_episodes
        
        # Create environment
        gym.register_envs(gymnasium_robotics)
        self.env = gym.make(env_name, render_mode=None)  # No rendering for training
        
        # Get environment dimensions
        self.state_dim = self.env.observation_space['observation'].shape[0]
        self.action_dim = self.env.action_space.shape[0]
        
        # Initialize components
        self.agent = PbRLAgent(self.state_dim, self.action_dim)
        self.preference_learner = PreferenceLearner(self.state_dim, self.action_dim)
        self.oracle = SyntheticPreferenceOracle(noise_level=0.1)
        
        # Training history
        self.training_history = {
            'episode_rewards': [],
            'preference_accuracy': [],
            'trajectory_lengths': [],
            'epsilon_values': []
        }
        
    def collect_trajectories(self, num_trajectories=10):
        """Collect multiple trajectories for preference learning"""
        trajectories = []
        
        print(f"Collecting {num_trajectories} trajectories...")
        for i in tqdm(range(num_trajectories)):
            trajectory = self.agent.collect_trajectory(self.env, self.max_steps)
            trajectories.append(trajectory)
            
            # Add to agent's buffer
            self.agent.add_trajectory(trajectory)
        
        return trajectories
    
    def elicit_preferences(self, trajectories, num_preferences=20):
        """Elicit preferences between trajectory pairs"""
        preferences = []
        
        print(f"Eliciting {num_preferences} preferences...")
        for _ in tqdm(range(num_preferences)):
            # Randomly select two trajectories
            idx_a, idx_b = np.random.choice(len(trajectories), 2, replace=False)
            trajectory_a = trajectories[idx_a]
            trajectory_b = trajectories[idx_b]
            
            # Get preference from oracle
            preference = self.oracle.get_preference(trajectory_a, trajectory_b)
            preferences.append((trajectory_a, trajectory_b, preference))
            
            # Add to preference learner
            self.preference_learner.add_preference(trajectory_a, trajectory_b, preference)
            self.agent.add_preference(trajectory_a, trajectory_b, preference)
        
        return preferences
    
    def evaluate_agent(self, num_eval_episodes=10):
        """Evaluate the current agent performance"""
        eval_rewards = []
        eval_lengths = []
        
        for _ in range(num_eval_episodes):
            trajectory = self.agent.collect_trajectory(self.env, self.max_steps)
            total_reward = sum(step['reward'] for step in trajectory)
            eval_rewards.append(total_reward)
            eval_lengths.append(len(trajectory))
        
        return {
            'mean_reward': np.mean(eval_rewards),
            'std_reward': np.std(eval_rewards),
            'mean_length': np.mean(eval_lengths),
            'rewards': eval_rewards
        }
    
    def evaluate_preference_accuracy(self, test_trajectories=None, num_tests=50):
        """Evaluate how well the learned preferences match oracle preferences"""
        if test_trajectories is None:
            test_trajectories = self.collect_trajectories(10)
        
        correct_predictions = 0
        total_predictions = 0
        
        for _ in range(num_tests):
            # Randomly select two trajectories
            idx_a, idx_b = np.random.choice(len(test_trajectories), 2, replace=False)
            trajectory_a = test_trajectories[idx_a]
            trajectory_b = test_trajectories[idx_b]
            
            # Get oracle preference
            oracle_preference = self.oracle.get_preference(trajectory_a, trajectory_b)
            
            # Get learned preference
            learned_prob = self.preference_learner.compare_trajectories(trajectory_a, trajectory_b)
            learned_preference = 0 if learned_prob > 0.5 else 1
            
            if oracle_preference == learned_preference:
                correct_predictions += 1
            total_predictions += 1
        
        return correct_predictions / total_predictions if total_predictions > 0 else 0
    
    def run_experiment(self):
        """Run the complete PbRL experiment"""
        print("Starting PbRL Experiment on FetchPush-v3")
        print(f"State dimension: {self.state_dim}")
        print(f"Action dimension: {self.action_dim}")
        print(f"Max steps per episode: {self.max_steps}")
        print(f"Total episodes: {self.num_episodes}")
        
        # Initial trajectory collection
        initial_trajectories = self.collect_trajectories(20)
        
        # Main training loop
        for episode in tqdm(range(self.num_episodes), desc="Training Episodes"):
            # Collect new trajectories
            new_trajectories = self.collect_trajectories(5)
            
            # Elicit preferences
            if episode % 10 == 0:  # Elicit preferences every 10 episodes
                self.elicit_preferences(new_trajectories, 10)
                
                # Train preference learner
                self.preference_learner.train_reward_network(epochs=50)
                
                # Train agent
                self.agent.train_preference_network(batch_size=16)
            
            # Evaluate performance
            if episode % 50 == 0:
                eval_results = self.evaluate_agent(10)
                preference_accuracy = self.evaluate_preference_accuracy()
                
                self.training_history['episode_rewards'].append(eval_results['mean_reward'])
                self.training_history['preference_accuracy'].append(preference_accuracy)
                self.training_history['epsilon_values'].append(self.agent.epsilon)
                
                print(f"Episode {episode}:")
                print(f"  Mean Reward: {eval_results['mean_reward']:.3f} ± {eval_results['std_reward']:.3f}")
                print(f"  Preference Accuracy: {preference_accuracy:.3f}")
                print(f"  Epsilon: {self.agent.epsilon:.3f}")
            
            # Update exploration rate
            self.agent.update_epsilon()
        
        print("Experiment completed!")
        return self.training_history
    
    def visualize_results(self):
        """Visualize training results"""
        if not self.training_history['episode_rewards']:
            print("No training history to visualize")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot episode rewards
        axes[0, 0].plot(self.training_history['episode_rewards'])
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Evaluation Episode')
        axes[0, 0].set_ylabel('Mean Reward')
        axes[0, 0].grid(True)
        
        # Plot preference accuracy
        axes[0, 1].plot(self.training_history['preference_accuracy'])
        axes[0, 1].set_title('Preference Learning Accuracy')
        axes[0, 1].set_xlabel('Evaluation Episode')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].grid(True)
        
        # Plot epsilon decay
        axes[1, 0].plot(self.training_history['epsilon_values'])
        axes[1, 0].set_title('Exploration Rate (Epsilon)')
        axes[1, 0].set_xlabel('Evaluation Episode')
        axes[1, 0].set_ylabel('Epsilon')
        axes[1, 0].grid(True)
        
        # Plot preference distribution
        if hasattr(self.preference_learner, 'preferences') and self.preference_learner.preferences:
            axes[1, 1].hist(self.preference_learner.preferences, bins=[0, 1, 2], align='left', rwidth=0.8)
            axes[1, 1].set_title('Preference Distribution')
            axes[1, 1].set_xlabel('Preference (0: A, 1: B)')
            axes[1, 1].set_ylabel('Count')
        
        plt.tight_layout()
        plt.show()
    
    def save_results(self, filename="pbrl_results.pkl"):
        """Save experiment results"""
        results = {
            'training_history': self.training_history,
            'agent_state': {
                'epsilon': self.agent.epsilon,
                'trajectory_buffer_size': len(self.agent.trajectory_buffer),
                'preference_buffer_size': len(self.agent.preference_buffer)
            },
            'preference_learner_state': {
                'num_preferences': len(self.preference_learner.preferences)
            }
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(results, f)
        
        print(f"Results saved to {filename}")
    
    def load_results(self, filename="pbrl_results.pkl"):
        """Load experiment results"""
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                results = pickle.load(f)
            
            self.training_history = results['training_history']
            print(f"Results loaded from {filename}")
        else:
            print(f"File {filename} not found")

def main():
    """Main function to run the experiment"""
    # Create and run experiment
    experiment = PbRLExperiment(
        env_name="FetchPush-v3",
        max_steps=100,
        num_episodes=200  # Reduced for faster testing
    )
    
    # Run the experiment
    history = experiment.run_experiment()
    
    # Visualize results
    experiment.visualize_results()
    
    # Save results
    experiment.save_results()
    
    # Close environment
    experiment.env.close()

if __name__ == "__main__":
    main() 