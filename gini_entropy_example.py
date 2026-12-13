
import math

# Dataset: each customer has two features and a purchase result
data = [
    {"A": "old", "B": "low",  "buy": 0},
    {"A": "old", "B": "high", "buy": 1},
    {"A": "new", "B": "high", "buy": 1},
    {"A": "new", "B": "high", "buy": 0},
    {"A": "new", "B": "high", "buy": 0},
    {"A": "new", "B": "high", "buy": 0},
    {"A": "new", "B": "high", "buy": 0}
]


# Calculate Gini impurity
def gini(group):
    total = len(group)

    if total == 0:
        return 0

    positive = sum(row["buy"] for row in group)
    negative = total - positive

    p_positive = positive / total
    p_negative = negative / total

    return 1 - p_positive**2 - p_negative**2


# Calculate Entropy
def entropy(group):
    total = len(group)

    if total == 0:
        return 0

    positive = sum(row["buy"] for row in group)
    negative = total - positive

    result = 0

    for count in [positive, negative]:
        if count > 0:
            probability = count / total
            result -= probability * math.log2(probability)

    return result


# Split dataset based on a feature
def split_data(feature):
    values = set(row[feature] for row in data)

    groups = []

    for value in values:
        group = [
            row for row in data
            if row[feature] == value
        ]
        groups.append(group)

    return groups


# Calculate weighted impurity after splitting
def weighted_impurity(groups, impurity_function):
    total = sum(len(group) for group in groups)

    result = 0

    for group in groups:
        weight = len(group) / total
        result += weight * impurity_function(group)

    return result


# Calculate gains for a feature
parent_gini = gini(data)
parent_entropy = entropy(data)

for feature in ["A", "B"]:

    groups = split_data(feature)

    child_gini = weighted_impurity(groups, gini)
    child_entropy = weighted_impurity(groups, entropy)

    gini_gain = parent_gini - child_gini
    information_gain = parent_entropy - child_entropy

    print("\nFeature:", feature)
    print("Gini Gain:", round(gini_gain, 6))
    print("Information Gain:", round(information_gain, 6))
