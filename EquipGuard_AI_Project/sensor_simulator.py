import random
import pandas as pd

FEATURE_NAMES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

def _create_candidate(scenario):
    if scenario == "normal":
        return {
            "Air temperature [K]": round(random.uniform(295, 307), 2),
            "Process temperature [K]": round(random.uniform(305, 317), 2),
            "Rotational speed [rpm]": random.randint(1400, 2100),
            "Torque [Nm]": round(random.uniform(25, 48), 2),
            "Tool wear [min]": random.randint(10, 120)
        }

    if scenario == "warning":
        return {
            "Air temperature [K]": round(random.uniform(303, 316), 2),
            "Process temperature [K]": round(random.uniform(312, 325), 2),
            "Rotational speed [rpm]": random.randint(1750, 2600),
            "Torque [Nm]": round(random.uniform(42, 65), 2),
            "Tool wear [min]": random.randint(90, 200)
        }

    if scenario == "failure":
        return {
            "Air temperature [K]": round(random.uniform(310, 325), 2),
            "Process temperature [K]": round(random.uniform(318, 335), 2),
            "Rotational speed [rpm]": random.randint(2100, 3200),
            "Torque [Nm]": round(random.uniform(55, 85), 2),
            "Tool wear [min]": random.randint(160, 250)
        }

    return {
        "Air temperature [K]": round(random.uniform(295, 325), 2),
        "Process temperature [K]": round(random.uniform(305, 335), 2),
        "Rotational speed [rpm]": random.randint(1400, 3200),
        "Torque [Nm]": round(random.uniform(25, 85), 2),
        "Tool wear [min]": random.randint(10, 250)
    }

def _probability(model, values):
    data = pd.DataFrame([[values[name] for name in FEATURE_NAMES]], columns=FEATURE_NAMES)
    probabilities = model.predict_proba(data)[0]
    classes = list(model.classes_)
    return float(probabilities[classes.index(1)]) if 1 in classes else 0.0

def generate_sensor_data(scenario="random", model=None, threshold=0.45):
    # Random input does not need model retries.
    if scenario == "random" or model is None:
        return _create_candidate(scenario)

    # Generate a small number of candidates and select the one
    # closest to the requested probability range.
    candidates = [_create_candidate(scenario) for _ in range(12)]

    if scenario == "normal":
        target = 0.15
        acceptable = lambda p: p < 0.30
    elif scenario == "warning":
        target = max(0.30, min(threshold - 0.03, 0.40))
        acceptable = lambda p: 0.30 <= p < threshold
    else:
        target = max(threshold + 0.10, 0.60)
        acceptable = lambda p: p >= threshold

    scored = [(abs(_probability(model, c) - target), c, _probability(model, c)) for c in candidates]
    valid = [item for item in scored if acceptable(item[2])]

    if valid:
        valid.sort(key=lambda item: item[0])
        return valid[0][1]

    scored.sort(key=lambda item: item[0])
    return scored[0][1]
