"""Read-only inference for an exported, numeric LightGBM review baseline.

The published baseline remains a separate ranking. Its probabilities are never
mixed with the evidential model or used as confirmed engineering labels.
The JSON export avoids adding a platform-specific LightGBM runtime dependency.
"""
import json
import math


def _softmax(values):
    largest = max(values)
    exp = [math.exp(v - largest) for v in values]
    total = sum(exp)
    return [v / total for v in exp]


class ReviewBaseline:
    def __init__(self, path, expected_observations, expected_causes):
        self.cfg = json.loads(path.read_text(encoding="utf-8"))
        if self.cfg["observations"] != expected_observations:
            raise ValueError("Review baseline observation order differs from the deployed contract")
        if self.cfg["causes"] != expected_causes:
            raise ValueError("Review baseline cause order differs from the deployed contract")
        if not self.cfg["temperature"] > 0:
            raise ValueError("Invalid review baseline temperature")
        classes = len(expected_causes)
        for model in self.cfg["models"]:
            if len(model["trees"]) % classes:
                raise ValueError("Invalid multiclass review baseline tree count")
            for tree in model["trees"]:
                n = len(tree["feature"])
                if any(len(tree[key]) != n for key in ("threshold", "left", "right", "value")):
                    raise ValueError("Invalid review baseline tree arrays")
                for i, feature in enumerate(tree["feature"]):
                    if feature == -1:
                        continue
                    if not 0 <= feature < len(expected_observations):
                        raise ValueError("Invalid review baseline feature index")
                    if not all(i < tree[key][i] < n for key in ("left", "right")):
                        raise ValueError("Invalid or cyclic review baseline tree")

    def predict_values(self, values):
        """Use the raw inspection values used by the current 12-field tree model."""
        if len(values) != len(self.cfg["observations"]) or not all(math.isfinite(v) for v in values):
            raise ValueError("Review baseline requires finite, complete inspection observations")
        classes = len(self.cfg["causes"])
        average = [0.0] * classes
        models = self.cfg["models"]
        for model in models:
            raw = [0.0] * classes
            for number, tree in enumerate(model["trees"]):
                node = 0
                while tree["feature"][node] >= 0:
                    feature = tree["feature"][node]
                    node = tree["left"][node] if values[feature] <= tree["threshold"][node] else tree["right"][node]
                raw[number % classes] += tree["value"][node]
            for i, p in enumerate(_softmax(raw)):
                average[i] += p / len(models)
        calibrated = _softmax([math.log(max(p, 1e-12)) / self.cfg["temperature"] for p in average])
        return {"name": self.cfg["full_name"], "version": self.cfg["version"],
                "probabilities": calibrated, "temperature": self.cfg["temperature"],
                "scope": self.cfg["scope"], "independent_ranking": True}
