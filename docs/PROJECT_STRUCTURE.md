# Project Structure

This document describes the organized folder structure of the PbRL FetchPush system.

## Directory Layout

```
gym_push/
├── main.py                          # Main entry point for all functionality
├── src/                            # Source code organized by functionality
│   ├── __init__.py                 # Package initialization
│   ├── core/                       # Core components
│   │   ├── __init__.py
│   │   ├── danger_zone_wrapper.py  # Environment wrapper for safety constraints
│   │   ├── aggregated_reward_model.py  # Neural network for reward learning
│   │   └── synthetic_preference_collector.py  # Preference generation with formulas
│   └── training/                   # Training components
│       ├── __init__.py
│       ├── pbrl_training_loop.py   # Main training orchestrator
│       ├── pbrl_agent.py           # Policy learning agent
│       ├── pbrl_experiment.py      # Experiment management
│       └── preference_learning.py  # Preference-based learning utilities
├── demos/                          # Demonstration scripts
│   ├── before_after_demo.py        # Before/after training comparison
│   ├── check_training_status.py    # Training progress visualization
│   ├── demo_danger_zone.py         # Danger zone demonstration
│   ├── demo_pbrl.py               # PbRL system demonstration
│   └── visual_demo.py             # Visual robot arm demonstration
├── tests/                          # Test suites
│   ├── test_implementation.py      # Comprehensive component tests
│   └── quick_test.py              # Quick dependency and logic tests
├── docs/                           # Documentation
│   ├── README.md                   # Main project documentation
│   ├── README_PBRL.md             # PbRL-specific documentation
│   ├── SOLUTION_SUMMARY.md        # Implementation summary
│   ├── PARAMETERS_AND_DEMO.md     # Parameters and demo guide
│   ├── PERSISTENT_TRAINING_GUIDE.md  # Training persistence guide
│   └── PROJECT_STRUCTURE.md       # This file
├── config/                         # Configuration files
│   ├── requirements.txt            # Python dependencies
│   ├── install.sh                 # Automated setup script
│   ├── main.py                    # Original main entry point
│   └── main_with_mujoco.py        # MuJoCo-specific entry point
├── pbrl_results/                   # Training outputs and results
│   ├── training_history.json       # Training progress data
│   ├── reward_model_iter_*.pth     # Saved reward models
│   ├── ppo_agent_iter_*.zip        # Saved PPO agents
│   ├── trajectories.npz            # Collected trajectory data
│   └── *.png                       # Generated plots and visualizations
└── style/                          # Styling and UI components
```

## Key Components

### Core Components (`src/core/`)

- **`danger_zone_wrapper.py`**: Implements a Gymnasium wrapper that adds a danger zone penalty to the FetchPush environment
- **`aggregated_reward_model.py`**: Neural network that learns to combine goal-reaching, danger-avoidance, and interaction rewards
- **`synthetic_preference_collector.py`**: Generates synthetic preferences using mathematical formulas with reward thresholds

### Training Components (`src/training/`)

- **`pbrl_training_loop.py`**: Main training orchestrator that coordinates trajectory collection, preference generation, and policy learning
- **`pbrl_agent.py`**: Policy learning agent using PPO from Stable-Baselines3
- **`preference_learning.py`**: Utilities for preference-based learning algorithms

### Demonstrations (`demos/`)

- **`visual_demo.py`**: Shows the robot arm in action with visual rendering
- **`before_after_demo.py`**: Compares robot behavior before and after training
- **`check_training_status.py`**: Visualizes training progress and statistics

### Tests (`tests/`)

- **`test_implementation.py`**: Comprehensive tests for all components
- **`quick_test.py`**: Quick validation tests for dependencies and basic functionality

## New Features

### Reward Threshold System

The preference collector now includes a reward threshold system to ensure meaningful comparisons:

- **`reward_threshold`**: Minimum reward difference required for valid preference comparisons
- **Threshold compliance tracking**: Monitors how many preferences meet the threshold
- **Statistical reporting**: Logs average, min, and max reward differences

### Advanced Preference Formulas

Multiple preference models are now available:

1. **Bradley-Terry**: `P(A ≻ B) = sigmoid((R_A - R_B) / τ)`
2. **Thurstone**: `P(A ≻ B) = Φ((R_A - R_B) / σ)` (normal CDF approximation)
3. **Plackett-Luce**: `P(A ≻ B) = exp(R_A/τ) / (exp(R_A/τ) + exp(R_B/τ))`
4. **BTL with Noise**: `P(A ≻ B) = sigmoid((R_A - R_B + ε) / τ)`

## Usage

### Quick Start

```bash
# Install dependencies
cd config && bash install.sh

# Train the system
python main.py train --quick

# Run demonstrations
python main.py demo
python main.py before-after

# Check training status
python main.py status
```

### Advanced Usage

```bash
# Resume training from checkpoint
python main.py train --resume --iterations 200

# Run comprehensive tests
python main.py test
```

## Benefits of New Structure

1. **Better Organization**: Related files are grouped together logically
2. **Clear Separation**: Core logic, training, demos, and tests are separated
3. **Easy Navigation**: Intuitive folder names and structure
4. **Maintainability**: Easier to find and modify specific components
5. **Extensibility**: New components can be easily added to appropriate folders
6. **Documentation**: Centralized docs folder with comprehensive guides
