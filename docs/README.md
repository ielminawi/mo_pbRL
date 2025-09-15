# Preference-based Reinforcement Learning (PbRL) on FetchPush

This project implements a complete Preference-based Reinforcement Learning (PbRL) system for the FetchPush robotics environment. The system learns from synthetic preferences between trajectory pairs to improve robot behavior with danger zone avoidance.

## 🚀 Quick Start

```bash
# 1. Setup (automated)
cd config && bash install.sh

# 2. Quick training demo
python main.py train --quick

# 3. Visual demonstration
python main.py demo

# 4. Before/after comparison
python main.py before-after
```

## 📁 Project Structure

The project is organized into logical folders for better maintainability:

```
gym_push/
├── main.py                    # 🎯 Main entry point
├── src/                       # 📦 Source code
│   ├── core/                  # 🧠 Core components
│   └── training/              # 🏋️ Training logic
├── demos/                     # 🎬 Demonstrations
├── tests/                     # 🧪 Test suites
├── docs/                      # 📚 Documentation
├── config/                    # ⚙️ Configuration
└── pbrl_results/              # 📊 Results & outputs
```

See [`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md) for detailed structure.

## 🎯 Key Features

### Core Components
- **Danger Zone Wrapper**: Adds safety constraints to FetchPush environment
- **Aggregated Reward Model**: Neural network learning goal + danger + interaction rewards
- **Synthetic Preference Collector**: Generates preferences with mathematical formulas

### Advanced Preference System
- **Reward Thresholds**: Ensures meaningful trajectory comparisons
- **Multiple Formulas**: Bradley-Terry, Thurstone, Plackett-Luce models
- **Statistical Tracking**: Monitors preference quality and threshold compliance

### Training & Evaluation
- **Persistent Training**: Resume training across sessions
- **Visual Demonstrations**: See robot arm learning in action
- **Before/After Comparisons**: Quantify learning progress
- **Comprehensive Logging**: Track all training metrics

## 🛠️ Installation

### Automated Setup (Recommended)
```bash
cd config && bash install.sh
```

### Manual Setup
```bash
# 1. Install dependencies
pip install -r config/requirements.txt

# 2. Install MuJoCo (for robotics environments)
# macOS:
brew install mujoco

# Ubuntu:
sudo apt-get install libgl1-mesa-glx libglew-dev libosmesa6-dev
```

## 📖 Usage Examples

### Training
```bash
# Quick training (10 iterations)
python main.py train --quick

# Full training (100 iterations)
python main.py train

# Resume training from checkpoint
python main.py train --resume --iterations 200
```

### Demonstrations
```bash
# Visual robot arm demo
python main.py demo

# Before/after training comparison
python main.py before-after

# Check training progress
python main.py status
```

### Testing
```bash
# Run comprehensive tests
python main.py test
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