import numpy as np
import random
import os
import joblib
n_states = 4

actions = ["charge_now", "delay_charging"]
n_actions = len(actions)


alpha = 0.1
gamma = 0.9
epsilon = 0.1
episodes = 2000

Q = np.zeros((n_states, n_actions))

def get_reward(state, action):
    if state in [0, 1]: 
        return 4 if action == 0 else 2
    else:                
        return -3 if action == 0 else 1

for _ in range(episodes):
    state = random.randint(0, n_states - 1)

    if random.random() < epsilon:
        action = random.randint(0, n_actions - 1)
    else:
        action = np.argmax(Q[state])

    reward = get_reward(state, action)
    Q[state, action] += alpha * (reward - Q[state, action])


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, '..'))
SAVED_MODELS_DIR = os.path.join(PROJECT_ROOT, 'saved_models')
os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

policy = {
    "Q": Q,
    "actions": actions,
    "state_definition": {
        0: "Off-peak & Low cost",
        1: "Off-peak & High cost",
        2: "Peak & Low cost",
        3: "Peak & High cost"
    }
}

save_path = os.path.join(SAVED_MODELS_DIR, "rl_policy.pkl")
joblib.dump(policy, save_path)

print("RL policy trained and saved to:", save_path)
