import gymnasium as gym
import numpy as np
import random

#Create taxi environment

env = gym.make('Taxi-v3')

#Initialise Q-table with zeros
state_space = env.observation_space.n # total number of states 
action_space = env.action_space.n # total number of actions 
Q = np.zeros((state_space, action_space)) # Q-table

#Parameters for Q- learning 
alpha = 0.1
gamma = 0.9
epsilon = 0.1 
episodes = 10000 

#Q- learning algorithm

for episode in range(episodes):
    state = env.reset()[0] # Reset environment and get initial state
    done = False 

    while not done:
        # Choose an action: Explore and Exploit 
        if random.uniform(0, 1) < epsilon:
            action = env.action_space.sample() # Explore: random action
        else:
            action = np.argmax(Q[state]) # Exploit: best action based on Q-table

        #Take the aciton and observe the outcome
        next_state, reward, done, _, _ = env.step(action)

        # Take the action and observe the outcome
        next_state, reward, done, _, _ = env.step(action)

        # Update Q-value using the Q-learning formula
        best_next_action = np.argmax(Q[next_state]) # best future action
        Q[state, action] = Q[state, action] + alpha * (
            reward + gamma * Q[next_state, best_next_action] - Q[state, action]
        )

        #Transition to the next state
        state = next_state

# Test the learned policy
state = env.reset()[0]
env.render()
done = False
total_reward = 0

print("\nTesting the learned policy:\n")
while not done:
    action = np.argmax(Q[state]) # Always take the best action
    state, reward, done, _, _ = env.step(action)
    total_reward += reward
    env.render()

print("f\nTotal reward received: {total_reward}")
