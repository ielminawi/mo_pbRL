# Preference-based Reinforcement Learning (PbRL) on FetchPush

This project implements a complete Preference-based Reinforcement Learning (PbRL) system for the FetchPush-v3 robotics environment. The system learns from human preferences between trajectory pairs to improve robot behavior.

## Overview

Preference-based Reinforcement Learning is a technique that allows robots to learn from human feedback in the form of preferences between different behaviors, rather than requiring explicit reward functions or demonstrations.

### Key Components

1. **PbRL Agent** (`pbrl_agent.py`): The main learning agent that collects trajectories and learns from preferences
2. **Preference Learning** (`preference_learning.py`): Neural network that learns to predict human preferences
3. **Experiment Runner** (`pbrl_experiment.py`): Complete experiment setup with training loops and evaluation
4. **Demo Scripts** (`demo_pbrl.py`): Interactive demonstrations of the system

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Make sure you have MuJoCo installed (required for gymnasium-robotics):
```bash
# On macOS
brew install mujoco

# On Ubuntu
sudo apt-get install libgl1-mesa-glx libglew-dev libosmesa6-dev
```

## Quick Start

### Basic Demo
Run the interactive demo to see PbRL in action:
```bash
python demo_pbrl.py
```

### Full Experiment
Run a complete PbRL experiment:
```bash
python pbrl_experiment.py
```

### Original Environment
Test the original FetchPush environment:
```bash
python main.py
```

## File Structure

```
gym_push/
├── main.py                    # Original FetchPush demo
├── main_with_mujoco.py        # Alternative demo with MuJoCo
├── pbrl_agent.py             # PbRL agent implementation
├── preference_learning.py     # Preference learning neural networks
├── pbrl_experiment.py        # Complete experiment runner
├── demo_pbrl.py              # Interactive demos
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## How PbRL Works

### 1. Trajectory Collection
The agent collects trajectories (sequences of state-action pairs) by interacting with the environment using an exploration policy.

### 2. Preference Elicitation
Human feedback is collected in the form of preferences between trajectory pairs:
- "I prefer trajectory A over trajectory B"
- This is much easier than providing explicit rewards or demonstrations

### 3. Reward Learning
A neural network learns to predict human preferences by:
- Taking trajectory pairs as input
- Outputting the probability that trajectory A is preferred over B
- Training on collected preference data

### 4. Policy Improvement
The learned reward function is used to improve the agent's policy, leading to better behavior over time.

## Usage Examples

### Basic PbRL Training
```python
from pbrl_agent import PbRLAgent
from preference_learning import PreferenceLearner, SyntheticPreferenceOracle
import gymnasium as gym
import gymnasium_robotics

# Setup environment
gym.register_envs(gymnasium_robotics)
env = gym.make("FetchPush-v3")

# Initialize components
agent = PbRLAgent(state_dim=25, action_dim=4)
preference_learner = PreferenceLearner(state_dim=25, action_dim=4)
oracle = SyntheticPreferenceOracle()

# Collect trajectories
trajectories = []
for _ in range(10):
    trajectory = agent.collect_trajectory(env, max_steps=100)
    trajectories.append(trajectory)

# Elicit preferences
for _ in range(20):
    idx_a, idx_b = np.random.choice(len(trajectories), 2, replace=False)
    preference = oracle.get_preference(trajectories[idx_a], trajectories[idx_b])
    preference_learner.add_preference(trajectories[idx_a], trajectories[idx_b], preference)

# Train preference learner
preference_learner.train_reward_network(epochs=100)
```

### Interactive Preference Elicitation
```python
# Show two trajectories and get human preference
traj_a = agent.collect_trajectory(env, max_steps=50)
traj_b = agent.collect_trajectory(env, max_steps=50)

# Human provides preference (0 for A, 1 for B)
preference = 0  # Human prefers trajectory A
preference_learner.add_preference(traj_a, traj_b, preference)
```

## Key Features

### Synthetic Oracle
The system includes a synthetic preference oracle that simulates human preferences based on ground truth rewards, making it easy to test and validate the approach.

### Visualization
Comprehensive visualization tools for:
- Training progress
- Preference distributions
- Trajectory comparisons
- Learning curves

### Interactive Demos
Multiple demo modes:
1. **Basic Demo**: Shows core PbRL functionality
2. **Interactive Demo**: Allows human preference input
3. **Progress Demo**: Shows learning over time

## Experiment Results

The system tracks several metrics:
- **Episode Rewards**: Performance of the agent over time
- **Preference Accuracy**: How well the learned preferences match ground truth
- **Exploration Rate**: Epsilon decay for exploration vs exploitation
- **Trajectory Lengths**: Distribution of episode lengths

## Customization

### Environment
To use a different environment, modify the environment creation in the experiment files:
```python
env = gym.make("YourEnvironment-v1")
```

### Network Architecture
Modify the neural network architectures in `preference_learning.py`:
```python
self.reward_network = nn.Sequential(
    nn.Linear(state_dim + action_dim, 512),  # Larger network
    nn.ReLU(),
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Linear(256, 1)
)
```

### Training Parameters
Adjust learning rates, batch sizes, and training epochs in the respective files.

## Troubleshooting

### MuJoCo Issues
If you encounter MuJoCo-related errors:
1. Ensure MuJoCo is properly installed
2. Check that the license file is in the correct location
3. Verify environment variables are set correctly

### Memory Issues
For large experiments, consider:
- Reducing batch sizes
- Using smaller networks
- Limiting trajectory buffer sizes

### Performance Issues
- Use `render_mode=None` for faster training
- Reduce the number of evaluation episodes
- Use smaller trajectory lengths for testing

## Research Applications

This implementation can be extended for:
- **Human-Robot Interaction**: Real human preference elicitation
- **Multi-objective Learning**: Learning from multiple preference sources
- **Active Learning**: Intelligent selection of trajectory pairs for comparison
- **Transfer Learning**: Applying learned preferences across different tasks

## Contributing

Feel free to extend this implementation with:
- New preference learning algorithms
- Different neural network architectures
- Additional evaluation metrics
- Support for other environments

## License

This project is open source and available under the MIT License. 