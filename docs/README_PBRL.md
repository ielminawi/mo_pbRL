# Preference-Based Reinforcement Learning with Danger Zone

This implementation demonstrates Preference-based Reinforcement Learning (PbRL) on the FetchPush-v1 environment with an added danger zone constraint.

## 🎯 **New Features (Latest Update)**

### **🔄 Persistent Training**
- **Continuous Learning**: Training now accumulates knowledge across sessions
- **Resume Capability**: Continue training from where you left off
- **Automatic Checkpointing**: Models and data saved every 100 iterations
- **Progress Tracking**: Detailed training history and statistics

### **🎬 Before/After Visualization**
- **Side-by-Side Comparison**: See robot behavior before vs after training
- **Real-time 3D Visualization**: Watch the robot arm in action
- **Performance Metrics**: Compare success rates, danger incursions, rewards
- **Statistical Analysis**: Detailed before/after analysis with plots

## 🚀 **Quick Start Guide**

### **Step 1: Initial Training**
```bash
# Quick training (2-3 hours) - recommended for testing
python pbrl_training_loop.py --quick

# Full training (33-50 hours)
python pbrl_training_loop.py --iterations 1000
```

### **Step 2: Check Training Status**
```bash
# Check current progress and plot results
python check_training_status.py
```

### **Step 3: Resume Training**
```bash
# Continue training from latest checkpoint
python pbrl_training_loop.py --resume
```

### **Step 4: Before/After Demo**
```bash
# See robot behavior before vs after training
python before_after_demo.py
```

### **Step 5: Visual Demo**
```bash
# Watch robot arm in action with 3D visualization
python visual_demo.py
```

## 📊 **Training Parameters**

### **Quick Training Settings** (Recommended for testing)
```python
num_envs = 2                    # Fewer environments
trajectory_length = 25          # Shorter trajectories
num_preferences_per_iter = 20   # Fewer preferences
reward_model_epochs = 50        # Fewer epochs
total_iterations = 50           # Fewer iterations
# Total time: ~2-3 hours
```

### **Full Training Settings** (Production)
```python
num_envs = 4                    # More environments
trajectory_length = 50          # Longer trajectories
num_preferences_per_iter = 50   # More preferences
reward_model_epochs = 100       # More epochs
total_iterations = 1000         # More iterations
# Total time: ~33-50 hours
```

## 🎬 **Visualization Features**

### **Before/After Demo** (`before_after_demo.py`)
- 🔴 **Before Training**: Random policy behavior
- 🟢 **After Training**: Learned policy behavior
- 📊 **Side-by-Side Comparison**: Performance metrics
- 📈 **Statistical Analysis**: Detailed improvement analysis
- 🎯 **3D Visualization**: Real-time robot arm movement

### **Visual Demo** (`visual_demo.py`)
- 🤖 **3D Robot Environment**: Real-time visualization
- ⚠️ **Danger Zone Highlighting**: Red area to avoid
- 📊 **Live Statistics**: Episode rewards, danger incursions
- 🎯 **Step-by-Step Commentary**: Detailed progress tracking

## 🔄 **Persistent Training Features**

### **Automatic Checkpointing**
- **Every 100 iterations**: Models and data automatically saved
- **Training History**: Complete progress tracking
- **Component Weights**: Evolution of goal vs safety vs interaction weights
- **Performance Metrics**: Success rates, danger rates, rewards

### **Resume Training**
```bash
# Continue from latest checkpoint
python pbrl_training_loop.py --resume

# Check current status
python check_training_status.py
```

### **Training Data Persistence**
- **Trajectories**: All collected trajectories saved
- **Preferences**: All preference pairs saved
- **Models**: Reward model and PPO agent saved
- **History**: Complete training history saved

## 📈 **Monitoring and Analysis**

### **Training Status Checker** (`check_training_status.py`)
```bash
# Check current progress
python check_training_status.py
```

**Shows:**
- 📊 Current iteration and progress
- 📈 Performance improvements over time
- 💾 Saved models and checkpoints
- 🎯 Component weight evolution
- 📊 Training data statistics

### **Progress Visualization**
- **Loss Curves**: Reward model training loss
- **Success Rates**: Episode success over time
- **Danger Rates**: Danger zone incursions over time
- **Component Weights**: Goal vs safety vs interaction weights

## 🎯 **Expected Outcomes**

### **Before Training (Random Policy)**
- 🔴 **Low Success Rate**: ~10-20% successful pushes
- ⚠️ **High Danger Rate**: ~30-50% danger incursions
- 📉 **Poor Performance**: Random, inefficient movements

### **After Training (Learned Policy)**
- 🟢 **High Success Rate**: ~70-90% successful pushes
- ✅ **Low Danger Rate**: ~5-15% danger incursions
- 📈 **Improved Performance**: Efficient, goal-directed movements
- 🧠 **Balanced Trade-offs**: Optimal goal vs safety balance

## 🎉 **Key Benefits**

1. **🔄 Continuous Learning**: Knowledge accumulates across training sessions
2. **🎬 Visual Feedback**: See robot behavior in real-time 3D
3. **📊 Detailed Analysis**: Comprehensive before/after comparison
4. **💾 Automatic Saving**: No data loss, always resume from latest
5. **🎯 Performance Tracking**: Monitor improvements over time
6. **🧠 Intelligent Behavior**: Robot learns to balance goals and safety

## 🚀 **Getting Started**

### **First Time Setup**
```bash
# 1. Install dependencies
./install.sh

# 2. Quick training test
python pbrl_training_loop.py --quick

# 3. Check results
python check_training_status.py

# 4. Visual demo
python before_after_demo.py
```

### **Continue Training**
```bash
# Resume from latest checkpoint
python pbrl_training_loop.py --resume

# Check progress
python check_training_status.py
```

### **Full Training**
```bash
# Complete training (33-50 hours)
python pbrl_training_loop.py --iterations 1000

# Monitor progress
python check_training_status.py
```

The robot will learn to **push blocks successfully while avoiding the danger zone** with **persistent knowledge accumulation**! 🎯 