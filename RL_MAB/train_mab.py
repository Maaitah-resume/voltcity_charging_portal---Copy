import random
import os
import joblib


def train_and_save_mab():
    random.seed(42)
    arms = ["fast_charger", "slow_charger", "smart_schedule"]

    true_rewards = {
        "fast_charger": 1.0,
        "slow_charger": 2.5,
        "smart_schedule": 3.5,
    }
    Q = {arm: 0.0 for arm in arms}   
    N = {arm: 0 for arm in arms}     
    epsilon = 0.1
    steps = 1000
    for _ in range(steps):
        if random.random() < epsilon:
            arm = random.choice(arms)      
        else:
            arm = max(Q, key=Q.get)       

        reward = true_rewards[arm] + random.uniform(-0.5, 0.5)

        N[arm] += 1
        Q[arm] = Q[arm] + (reward - Q[arm]) / N[arm]

    
    print("Average reward per strategy:")
    for arm in arms:
        print(f"{arm}: {Q[arm]:.2f} (pulled {N[arm]} times)")

    best_arm = max(Q, key=Q.get)
    print("\nBest global strategy:", best_arm)

    
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, '..'))
    SAVED_MODELS_DIR = os.path.join(PROJECT_ROOT, 'saved_models')
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

    policy = {
        "arms": arms,
        "Q": Q,
        "N": N,
        "epsilon": epsilon,
        "best_arm": best_arm
    }

    save_path = os.path.join(SAVED_MODELS_DIR, 'mab_policy.pkl')
    joblib.dump(policy, save_path)
    print(f"\nSaved MAB policy to {save_path}")


if __name__ == '__main__':
    train_and_save_mab()
