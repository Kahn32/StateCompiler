"""Choice accuracy, top-label ECE, multiclass Brier, and history bootstrap CIs."""

from collections import defaultdict
import math
import random


def validate(probabilities, gold):
    if not probabilities or len(probabilities) != len(gold):
        raise ValueError("Probabilities and gold labels need equal nonzero lengths")
    width = len(probabilities[0])
    for row, label in zip(probabilities, gold):
        if len(row) != width or width < 2 or any(not math.isfinite(p) or not 0 <= p <= 1 for p in row):
            raise ValueError("Invalid probability array")
        if not math.isclose(sum(row), 1, abs_tol=1e-5):
            raise ValueError("Probabilities must sum to one")
        if isinstance(label, bool) or not isinstance(label, int) or not 0 <= label < width:
            raise ValueError("Gold labels must be valid integer option indices")


def metrics(probabilities, gold, bins=15):
    validate(probabilities, gold)
    if bins < 1:
        raise ValueError("ECE needs at least one bin")
    correct, brier, buckets = [], [], [[] for _ in range(bins)]
    for row, label in zip(probabilities, gold):
        prediction = max(range(len(row)), key=row.__getitem__)
        hit = int(prediction == label)
        confidence = row[prediction]
        correct.append(hit)
        brier.append(sum((p - int(index == label)) ** 2 for index, p in enumerate(row)))
        buckets[min(int(confidence * bins), bins - 1)].append((hit, confidence))
    n = len(gold)
    ece = sum(abs(sum(hit - confidence for hit, confidence in bucket)) for bucket in buckets) / n
    return {"accuracy": sum(correct) / n, "ece": ece, "brier": sum(brier) / n}


def quantile(values, q):
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def bootstrap_ci(probabilities, gold, history_ids, *, repeats=2000, seed=42, bins=15):
    validate(probabilities, gold)
    if len(history_ids) != len(gold) or repeats < 1:
        raise ValueError("Bootstrap needs one history ID per question and positive repeats")
    groups = defaultdict(list)
    for index, history_id in enumerate(history_ids):
        groups[history_id].append(index)
    keys = sorted(groups)
    rng = random.Random(seed)
    draws = {name: [] for name in ("accuracy", "ece", "brier")}
    for _ in range(repeats):
        indices = [index for key in rng.choices(keys, k=len(keys)) for index in groups[key]]
        result = metrics([probabilities[i] for i in indices], [gold[i] for i in indices], bins)
        for name, value in result.items():
            draws[name].append(value)
    return {name: [quantile(values, 0.025), quantile(values, 0.975)] for name, values in draws.items()}


def summarize(rows, repeats=2000, seed=42):
    """Rows use the common parquet schema. Bootstrap conversations as clusters."""
    groups = defaultdict(list)
    for row in rows:
        if row["status"] == "ok":
            groups[(row["dataset"], row["method"], "all")].append(row)
            groups[(row["dataset"], row["method"], row["question_type"])].append(row)
    output = []
    for (dataset, method, kind), group in sorted(groups.items()):
        probabilities = [row["probabilities"] for row in group]
        gold = [row["gold_index"] for row in group]
        ids = [row["history_id"] for row in group]
        output.append({"dataset": dataset, "method": method, "question_type": kind,
                       "questions": len(group), "histories": len(set(ids)),
                       **metrics(probabilities, gold),
                       "ci95": bootstrap_ci(probabilities, gold, ids, repeats=repeats, seed=seed),
                       "bootstrap_unit": "history"})
    return output
