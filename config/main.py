import gymnasium as gym
import gymnasium_robotics

# Register robotics environments
gym.register_envs(gymnasium_robotics)

# Create the environment
env = gym.make("FetchPush-v3", render_mode="human")

obs, info = env.reset()
for _ in range(300):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    env.render()
    if terminated or truncated:
        obs, info = env.reset()

env.close()