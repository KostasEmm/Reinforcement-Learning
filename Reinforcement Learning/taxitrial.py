import gymnasium as gym 
import numpy as np 
import random 

def initialise_Q_values(state_space, action_space):
    return np.zeros((state_space, action_space))

def q_learning(env, q_table, num_episodes, alpha, gamma, epsilon):
    for episode in range(num_episodes):
        state, _ = env.reset()
        done = False

        while not done:
            # Choose action: Explore or Exploit
            if random.uniform(0, 1) < epsilon:
                action = env.action_space.sample() # Explore: random action
            else: 
                action = np.argmax(q_table[state]) # Exploit: Best action from Q-table
            
            #Take the action and observe the outcome
            next_state, reward, done, _, _ = env.step(action)

            #Q - value update
            best_next_action = np.max(q_table[next_state])
            q_table[state, action] += alpha * (reward + gamma * best_next_action - q_table[state, action])

            #Transition to next state
            state = next_state
    return q_table

def test_policy(env, q_table):
    state, _ = env.reset()
    done = False
    total_reward = 0

    print("\nTesting the learned policy:")
    env.render()

    while not done:
        action = np.argmax(q_table[state]) # Choose the best action
        state, reward, done, _, _ = env.step(action)
        total_reward += reward
        env.render()
    
    print(f"\n Total reward received: {total_reward}")

def main():
    # create the Taxi-v3 environment
    env = gym.make("Taxi-v3")

    # Initialise Q-table
    state_space = env.observation_space.n # Number of states
    action_space = env.action_space.n # Number of actions
    q_table = initialise_Q_values(state_space, action_space)

    # Q learning parameters
    num_episodes = 10000
    alpha = 0.1
    gamma = 0.9
    epsilon = 0.1

    #Train the Q-table
    test_policy(env, q_table)

if __name__ == "__main__":
    main()