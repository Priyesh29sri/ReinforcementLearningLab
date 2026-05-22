import gymnasium as gym
import time

# Create environment
env = gym.make("FrozenLake-v1", render_mode="human")

# Reset environment
env.reset()

# Render environment
env.render()

# Print observation space
print(env.observation_space)

# Print action space
print(env.action_space)

# Print transition probabilities
print(env.unwrapped.P[0][2])

# Deterministic action
print("Deterministic Action:")

next_state, reward, done, _, _ = env.step(2)

print("Next state:", next_state)
print("Reward:", reward)
print("Done:", done)

env.render()

time.sleep(2)

# Random action
print("Random Action:")

rnd_action = env.action_space.sample()

next_state, reward, done, _, _ = env.step(rnd_action)

print("Next state:", next_state)
print("Reward:", reward)
print("Done:", done)

env.render()

time.sleep(2)

# Generate episode
env.reset()

num_timesteps = 20

for t in range(num_timesteps):

    rnd_action = env.action_space.sample()

    next_state, reward, done, _, _ = env.step(rnd_action)

    print(
        "Time:", t+1,
        "Next State:", next_state,
        "Reward:", reward,
        "Done:", done
    )

    env.render()

    time.sleep(1)

    if done:
        break

env.close()