import numpy as np
import skfuzzy as fuzz

# ===============================
# UNIVERSES
# ===============================

urgency_universe = np.arange(0, 11, 1)      # 0–10
budget_universe = np.arange(0, 101, 1)      # USD
time_universe = np.arange(0, 301, 1)        # minutes
cost_universe = np.arange(0, 51, 1)         # USD

comfort_universe = np.arange(0, 101, 1)
strategy_universe = np.arange(0, 101, 1)

# ===============================
# MEMBERSHIP FUNCTIONS
# ===============================

# Urgency (user input)
urgency_low = fuzz.trimf(urgency_universe, [0, 0, 4])
urgency_med = fuzz.trimf(urgency_universe, [3, 5, 7])
urgency_high = fuzz.trimf(urgency_universe, [6, 10, 10])

# Budget (user input)
budget_low = fuzz.trimf(budget_universe, [0, 0, 40])
budget_med = fuzz.trimf(budget_universe, [30, 55, 75])
budget_high = fuzz.trimf(budget_universe, [70, 100, 100])

# Time (model output)
time_short = fuzz.trimf(time_universe, [0, 0, 60])
time_med = fuzz.trimf(time_universe, [40, 120, 200])
time_long = fuzz.trimf(time_universe, [160, 300, 300])

# Cost (model output)
cost_low = fuzz.trimf(cost_universe, [0, 0, 15])
cost_med = fuzz.trimf(cost_universe, [10, 20, 30])
cost_high = fuzz.trimf(cost_universe, [25, 50, 50])

# Outputs
comfort_low = fuzz.trimf(comfort_universe, [0, 0, 40])
comfort_med = fuzz.trimf(comfort_universe, [30, 55, 75])
comfort_high = fuzz.trimf(comfort_universe, [65, 100, 100])

strategy_slow = fuzz.trimf(strategy_universe, [0, 0, 40])
strategy_balanced = fuzz.trimf(strategy_universe, [30, 50, 70])
strategy_fast = fuzz.trimf(strategy_universe, [60, 100, 100])

# ===============================
# FUZZY EVALUATION
# ===============================

def evaluate_fuzzy(urgency, budget, time_pred, cost_pred):
    """
    Inputs:
    - urgency (user input)
    - budget (user input)
    - time_pred (model output)
    - cost_pred (model output)

    Outputs:
    - comfort_score (0–100)
    - strategy_score (0–100)
    """

    u_low = fuzz.interp_membership(urgency_universe, urgency_low, urgency)
    u_med = fuzz.interp_membership(urgency_universe, urgency_med, urgency)
    u_high = fuzz.interp_membership(urgency_universe, urgency_high, urgency)

    b_low = fuzz.interp_membership(budget_universe, budget_low, budget)
    b_med = fuzz.interp_membership(budget_universe, budget_med, budget)
    b_high = fuzz.interp_membership(budget_universe, budget_high, budget)

    t_short = fuzz.interp_membership(time_universe, time_short, time_pred)
    t_long = fuzz.interp_membership(time_universe, time_long, time_pred)

    c_low = fuzz.interp_membership(cost_universe, cost_low, cost_pred)
    c_high = fuzz.interp_membership(cost_universe, cost_high, cost_pred)

    # ===============================
    # RULES
    # ===============================

    # Comfort rules
    r1 = np.fmin(u_low, np.fmin(t_long, c_high))
    r2 = np.fmin(u_med, np.fmin(t_short, c_low))
    r3 = np.fmin(u_high, np.fmin(t_short, c_high))
    r4 = np.fmin(b_low, c_high)
    r5 = np.fmin(b_high, c_low)

    comfort_activation = np.fmax(
        np.fmin(r1, comfort_low),
        np.fmax(
            np.fmin(r2, comfort_high),
            np.fmax(
                np.fmin(r3, comfort_med),
                np.fmax(
                    np.fmin(r4, comfort_low),
                    np.fmin(r5, comfort_high)
                )
            )
        )
    )

    # Strategy rules
    s1 = np.fmin(u_high, strategy_fast)
    s2 = np.fmin(b_low, strategy_slow)
    s3 = np.fmin(u_med, strategy_balanced)

    strategy_activation = np.fmax(s1, np.fmax(s2, s3))

    comfort_value = fuzz.defuzz(comfort_universe, comfort_activation, 'centroid')
    strategy_value = fuzz.defuzz(strategy_universe, strategy_activation, 'centroid')

    return round(float(comfort_value), 2), round(float(strategy_value), 2)
