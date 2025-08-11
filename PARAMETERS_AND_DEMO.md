# 🎯 Parameters and Demonstration Guide

## 📊 **Current Parameters**

### **Training Parameters** (from `pbrl_training_loop.py`)

```python
# Core Parameters
env_name = "FetchPush-v3"           # Environment version (auto-detects v3, v2, v1)
state_dim = 25                      # State dimension (auto-detected)
hidden_dim = 256                    # Neural network hidden dimension
learning_rate = 1e-3                # Learning rate for reward model
gamma = 0.99                        # Discount factor
danger_penalty = -10.0              # Penalty for entering danger zone

# Environment Parameters
num_envs = 4                        # Number of parallel environments
trajectory_length = 50              # Maximum trajectory length

# Preference Learning Parameters
num_preferences_per_iter = 50       # Preferences collected per iteration
reward_model_epochs = 100           # Epochs to train reward model per iteration

# PPO Parameters
ppo_steps_per_iter = 2048           # PPO steps per iteration
total_iterations = 1000             # Total training iterations

# Output Parameters
save_dir = "./pbrl_results"         # Directory to save results
```

### **Danger Zone Parameters** (from `danger_zone_wrapper.py`)

```python
# Danger Zone Boundaries (10cm × 10cm × 2cm)
danger_zone = {
    'x_min': 1.29,  # x ∈ [1.29, 1.39]
    'x_max': 1.39,
    'y_min': 0.70,  # y ∈ [0.70, 0.80]
    'y_max': 0.80,
    'z_min': 0.42,  # z ∈ [0.42, 0.44]
    'z_max': 0.44
}
danger_penalty = -10.0              # Penalty when block enters danger zone
```

## 🎬 **Demonstration Capabilities**

### **1. Visual Demonstration** (`visual_demo.py`)

**What it shows:**
- 🤖 **Robot arm in action** with 3D visualization
- 🎯 **Random policy behavior** (before learning)
- 🧠 **Learned policy behavior** (after training)
- ⚠️ **Danger zone visualization** and penalties
- 📊 **Training progress** and statistics

**How to run:**
```bash
# Run visual demonstration
python visual_demo.py
```

**Features:**
- ✅ **Real-time 3D visualization** of robot arm
- ✅ **Danger zone highlighting** (red area)
- ✅ **Step-by-step commentary** and statistics
- ✅ **Episode summaries** with success/danger metrics
- ✅ **Training progress display** (if available)

### **2. Quick Demo** (`demo_danger_zone.py`)

**What it shows:**
- 🧪 **Component testing** without visualization
- 📊 **Statistics and metrics**
- 🔄 **Preference collection** simulation

**How to run:**
```bash
# Run quick demo (no visualization)
python demo_danger_zone.py
```

### **3. Full Training** (`pbrl_training_loop.py`)

**What it does:**
- 🎯 **Complete training loop** with all components
- 📈 **Progress logging** and statistics
- 💾 **Model saving** and checkpointing
- 📊 **Results visualization** and plotting

**How to run:**
```bash
# Run full training
python pbrl_training_loop.py
```

## 🎯 **Customization Options**

### **Quick Parameter Changes**

```python
# For faster training (shorter)
training_loop = PbRLTrainingLoop(
    num_envs=2,                     # Fewer environments
    trajectory_length=25,           # Shorter trajectories
    num_preferences_per_iter=20,    # Fewer preferences
    reward_model_epochs=50,         # Fewer epochs
    total_iterations=100,           # Fewer iterations
)

# For more thorough training (longer)
training_loop = PbRLTrainingLoop(
    num_envs=8,                     # More environments
    trajectory_length=100,          # Longer trajectories
    num_preferences_per_iter=100,   # More preferences
    reward_model_epochs=200,        # More epochs
    total_iterations=2000,          # More iterations
)
```

### **Danger Zone Customization**

```python
# Custom danger zone
danger_zone = {
    'x_min': 1.25,  # Different location
    'x_max': 1.35,
    'y_min': 0.65,
    'y_max': 0.75,
    'z_min': 0.40,
    'z_max': 0.45
}

# Different penalty
danger_penalty = -20.0  # More severe penalty
```

## 📊 **Expected Training Time**

### **Current Settings:**
- **Per iteration**: ~2-3 minutes
- **Total training**: ~33-50 hours (1000 iterations)
- **Memory usage**: ~2-4 GB RAM
- **GPU**: Not required (CPU-only)

### **Quick Training (Recommended for testing):**
```python
# Quick training settings
training_loop = PbRLTrainingLoop(
    num_envs=2,
    trajectory_length=25,
    num_preferences_per_iter=20,
    reward_model_epochs=50,
    total_iterations=50,  # ~2-3 hours total
)
```

## 🎬 **Visualization Features**

### **What You'll See:**

1. **3D Robot Environment:**
   - 🤖 Robotic arm (Fetch robot)
   - 📦 Block to be pushed
   - 🎯 Target location
   - 🔴 Danger zone (red area)

2. **Real-time Statistics:**
   - 📊 Episode rewards
   - ⚠️ Danger incursions
   - ✅ Success/failure status
   - 🎯 Component weights

3. **Training Progress:**
   - 📈 Loss curves
   - 🎯 Success rates
   - ⚠️ Danger rates
   - 🔧 Component evolution

## 🚀 **Getting Started**

### **Step 1: Quick Test**
```bash
# Test core components
python quick_test.py
```

### **Step 2: Visual Demo**
```bash
# See robot in action
python visual_demo.py
```

### **Step 3: Full Training**
```bash
# Start training (will take several hours)
python pbrl_training_loop.py
```

### **Step 4: Monitor Progress**
```bash
# Check training results
ls -la pbrl_results/
cat pbrl_results/training_history.json
```

## 🎯 **Key Metrics to Watch**

1. **Success Rate**: Percentage of successful pushes
2. **Danger Rate**: Percentage of steps in danger zone
3. **Reward Loss**: How well reward model fits preferences
4. **Component Weights**: Importance of goal vs. safety vs. interaction

## 🎉 **Expected Outcomes**

After training, you should see:
- ✅ **Higher success rates** (pushing blocks to target)
- ⚠️ **Lower danger rates** (avoiding danger zone)
- 🧠 **Balanced component weights** (goal vs. safety trade-offs)
- 📈 **Decreasing reward loss** (better preference modeling)

The robot should learn to **push blocks successfully while avoiding the danger zone**! 🎯 