import gymnasium as gym
import gymnasium_robotics
from gymnasium_robotics.utils.mujoco_utils import MujocoModel

# Register environments
gym.register_envs(gymnasium_robotics)

# Force Mujoco backend (not mujoco-py)
MujocoModel.set_backend("mujoco")

# Now load the env
env = gym.make("FetchPush-v3", render_mode="human")

obs, info = env.reset()
for _ in range(300):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    env.render()
    if terminated or truncated:
        obs, info = env.reset()

env.close()
