from data_loader import load_normalized_data


class Node:
    def __init__(self, feature_index, threshold):
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = None
        self.right = None
        self.value = None


class DecisionTree:
    def __init__(
        self,
        max_depth,
        min_samples_split,
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    def fit(self, X_normalized, Y):
        self.root = self._build_tree(X_normalized, Y)

    def _build_tree(self, X_normalized, Y, depth=0):
        leaf = Node(None, None)
        leaf.value = self._most_common_label(Y)
        if depth == self.max_depth:
            return leaf
        if len(Y) < self.min_samples_split:
            return leaf
        if len(set(Y)) == 1:
            return leaf

    def _most_common_label(self, Y):
        label_occurences = {label: 0 for label in set(Y)}
        for y_value in Y:
            label_occurences[y_value] += 1
        return max(label_occurences, key=lambda label: label_occurences[label])

    def _best_split(self, X_normalized, Y):
        best_feature_index = None
        best_threshold = None
        best_gini = float("inf")

        for feature_index in range(len(X_normalized[0])):
            thresholds = set([row[feature_index] for row in X_normalized])
            for value in thresholds:
                Y_left = [
                    Y[index]
                    for index in range(len(X_normalized))
                    if X_normalized[index][feature_index] < value
                ]
                Y_right = [
                    Y[index]
                    for index in range(len(X_normalized))
                    if X_normalized[index][feature_index] >= value
                ]

                if len(Y_left) == 0 or len(Y_right) == 0:
                    continue

                n_samples = len(Y)
                weighted_gini = (len(Y_left) / n_samples) * self._gini(Y_left) + (
                    len(Y_right) / n_samples
                ) * self._gini(Y_right)

                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feature_index = feature_index
                    best_threshold = value

        return best_feature_index, best_threshold

    def _gini(self, Y):
        occurence = {label: 0 for label in set(Y)}
        for y_value in Y:
            occurence[y_value] += 1
        proportion_label = [occurence[label] / len(Y) for label in occurence]

        return 1 - sum(proportion**2 for proportion in proportion_label)
