#!/bin/bash

# Installation script for PbRL with Danger Zone

echo "🚀 Installing PbRL with Danger Zone..."

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 is not installed. Please install Python 3.8+ first."
    exit 1
fi

# Check Python version
python_version=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
echo "✓ Python version: $python_version"

# Create virtual environment if it doesn't exist
if [ ! -d ".venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv .venv
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source .venv/bin/activate

# Upgrade pip
echo "⬆️  Upgrading pip..."
pip install --upgrade pip

# Install basic dependencies
echo "📥 Installing basic dependencies..."
pip install -r requirements.txt

# Try to install MuJoCo
echo "🎯 Installing MuJoCo..."

# Try to install mujoco (for FetchPush-v3)
if pip install mujoco &> /dev/null; then
    echo "✓ Successfully installed mujoco (for FetchPush-v3)"
    mujoco_installed=true
else
    echo "⚠️  Failed to install mujoco, trying mujoco-py..."
    mujoco_installed=false
fi

# Try to install mujoco-py (for FetchPush-v1)
if [ "$mujoco_installed" = false ]; then
    if pip install mujoco-py &> /dev/null; then
        echo "✓ Successfully installed mujoco-py (for FetchPush-v1)"
        echo "⚠️  Note: You may need to set MUJOCO_GL=glfw for mujoco-py to work"
        export MUJOCO_GL=glfw
    else
        echo "❌ Failed to install both mujoco and mujoco-py"
        echo "   Please install MuJoCo manually:"
        echo "   1. Download from https://mujoco.org/"
        echo "   2. Install mujoco-py: pip install mujoco-py"
        echo "   3. Set environment variable: export MUJOCO_GL=glfw"
    fi
fi

# Test installation
echo "🧪 Testing installation..."
python3 -c "
import sys
try:
    import gymnasium as gym
    import gymnasium_robotics
    print('✓ Gymnasium and robotics environments imported successfully')
except ImportError as e:
    print(f'✗ Failed to import gymnasium: {e}')
    sys.exit(1)

try:
    # Try different environment versions
    env_names = ['FetchPush-v3', 'FetchPush-v2', 'FetchPush-v1']
    env = None
    
    for env_name in env_names:
        try:
            env = gym.make(env_name)
            print(f'✓ Successfully created {env_name}')
            env.close()
            break
        except Exception as e:
            print(f'✗ Failed to create {env_name}: {e}')
            continue
    
    if env is None:
        print('❌ Could not create any FetchPush environment')
        print('   Please install MuJoCo or mujoco-py')
        sys.exit(1)
    else:
        print('🎉 Installation successful!')
        
except Exception as e:
    print(f'✗ Test failed: {e}')
    sys.exit(1)
"

if [ $? -eq 0 ]; then
    echo ""
    echo "🎉 Installation completed successfully!"
    echo ""
    echo "Next steps:"
    echo "1. Activate the virtual environment: source .venv/bin/activate"
    echo "2. Run the demo: python demo_danger_zone.py"
    echo "3. Run tests: python test_implementation.py"
    echo "4. Start training: python pbrl_training_loop.py"
    echo ""
    echo "For more information, see README_PBRL.md"
else
    echo ""
    echo "❌ Installation failed. Please check the errors above."
    echo ""
    echo "Troubleshooting:"
    echo "1. Make sure you have Python 3.8+ installed"
    echo "2. Install MuJoCo manually if needed"
    echo "3. Check the README_PBRL.md for detailed instructions"
fi 