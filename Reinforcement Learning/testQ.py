import random
delta = {}
Q = {}

delta['s1'] = {'N':'s1', 'E':'s2', 'S':'s4', 'W':'s1'}
delta['s2'] = {'N':'s2', 'E':'s3', 'S':'s5', 'W':'s1'}
delta['s3'] = {'N':'s3', 'E':'s3', 'S':'s6', 'W':'s2'}
delta['s4'] = {'N':'s1', 'E':'s5', 'S':'s4', 'W':'s4'}
delta['s5'] = {'N':'s2', 'E':'s6', 'S':'s5', 'W':'s4'}
delta['s6'] = {'N':'s3', 'E':'s6', 'S':'s6', 'W':'s5'}

Q['s1'] = {'N':0, 'E':0, 'S':0, 'W':0}
Q['s2'] = {'N':0, 'E':0, 'S':0, 'W':0}
Q['s3'] = {'N':0, 'E':0, 'S':0, 'W':0}
Q['s4'] = {'N':0, 'E':0, 'S':0, 'W':0}
Q['s5'] = {'N':0, 'E':0, 'S':0, 'W':0}
Q['s6'] = {'N':0, 'E':0, 'S':0, 'W':0}

def num2Action(action):
    if action == 1:
        a = 'N'
    elif action == 2:
        a = 'E'
    elif action == 3:
        a = 'S'
    else:
        a = 'W'
    return a

# find and return the action which will lead to the maximum Q, given the current state s

def findMaxAction(s):
    max_so_far = Q[s]['N']
    max_action = 'N'

    if Q[s]['E'] > max_so_far:
        max_so_far = Q[s]['E']
        max_action = 'E'

    if Q[s]['S'] > max_so_far:
        max_so_far = Q[s]['S']
        max_action = 'S'

    if Q[s]['W'] > max_so_far:
        max_so_far = Q[s]['W']
        max_action = 'W'

    return max_action   

def displayQ():
    print('s1: -> ', Q['s1'])
    print('s2: -> ', Q['s2'])
    print('s3: -> ', Q['s3'])
    print('s4: -> ', Q['s4'])
    print('s5: -> ', Q['s5'])
    print('s6: -> ', Q['s6'])

# apply Q-learning
def Q_learning():
    gamma = 0.9

    #Run many episodes
    for e in range(10000):
        #Run 1 episode of the problem (until state 'G' is reached)

        #Start from random state s

        s = random.randint(1, 6)
        s = 's' + str(s) # current state

        while s != 's3':
            # 1. Select an action and execute it
            a = random.randint(1, 4)
            a = num2Action(a)

            # 2. Observe the new state s'
            s_new = delta[s][a]

            if __debug__:
                print(s, '(', a, ')', '->', s_new)
            
            # 3. Receive immediate reward r 

            if s_new == 's3':
                r = 100
            else:
                r = 0

            # 4. Update the table entry for \hat {Q}(s,a) as follows:
            # \Qhat (s,a) -> r + gamma*max_{a'}[Qhat(s', a')]
            # where s' is the next state after applying action a in state s

            if s_new != s :
                a_next = findMaxAction(s_new)
                Q[s][a] = r + gamma*Q[s_new][a_next]

            # 5. s <- s'
            # The new state becomes the next current state
            s = s_new

    displayQ()

# the starting point of program execution

def main():
    Q_learning()

if __name__ == "__main__":
    main()



    