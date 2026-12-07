"""Calculate paired memory contrasts, cluster uncertainty and sensitivities."""
import collections
import numpy as np
METRICS = ("FA_evidence","IC_evidence","RC_evidence")

def mean(values):
    return float(np.mean(values)) if len(values) else None

def pair_records(records, cases, arms):
    expected = {(key, arm) for key in cases for arm in arms}
    if set(records) != expected:
        raise ValueError("Missing or extra paired record")
    result = []
    for key, case in sorted(cases.items()):
        left, right = (records[key, arm] for arm in arms)
        if (left["score"]["selected_ids"] != right["score"]["selected_ids"] or
                left["score"]["selector_key"] != right["score"]["selector_key"]):
            raise ValueError("The two arms have different reference selections")
        result.append(dict(case=case, without=left, with_memory=right))
    return result


def cluster_stats(values, labels, draws=20000, seed=20261031):
    'Bootstrap whole clusters; exact sign-flips assume cluster symmetry.'
    if not values:
        return None
    groups = collections.defaultdict(list)
    for value, label in zip(values, labels):
        groups[label].append(value)
    keys = sorted(groups)
    sums = np.array([sum(groups[k]) for k in keys])
    counts = np.array([len(groups[k]) for k in keys])
    n = len(keys)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(draws, n))
    bootstrap = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    if n > 16:
        raise ValueError("Exact sign-flip limited to 16 clusters")
    bits = (np.arange(2 ** n, dtype=np.uint32)[:, None] >> np.arange(n)) & 1
    permuted = ((2 * bits.astype(float) - 1) * sums).sum(axis=1) / counts.sum()
    observed = sum(values) / len(values)
    leave_one_out = [(sums.sum() - sums[i]) / (counts.sum() - counts[i])
                     for i in range(n) if counts.sum() > counts[i]]
    return dict(clusters=n, pairs=len(values), delta=observed,
                percentile_ci95=np.quantile(bootstrap, [.025, .975]).tolist(),
                exact_signflip_p=float(np.mean(abs(permuted) >= abs(observed) - 1e-12)),
                signflip_assignments=2 ** n, bootstrap_draws=draws, seed=seed,
                leave_one_cluster_out_range=[min(leave_one_out), max(leave_one_out)] if leave_one_out else None,
                equal_cluster_weight_delta=float(np.mean(sums / counts)),
                positive_clusters=int(sum(sums > 1e-12)),
                negative_clusters=int(sum(sums < -1e-12)))


def contrast(pairs, metric, inference=False):
    left = [p["without"]["score"][metric] for p in pairs]
    right = [p["with_memory"]["score"][metric] for p in pairs]
    indices = [i for i, (a, b) in enumerate(zip(left, right)) if a is not None and b is not None]
    changes = [right[i] - left[i] for i in indices]
    result = dict(total_pairs=len(pairs), matched=len(indices),
        without_mean=mean([left[i] for i in indices]), with_memory_mean=mean([right[i] for i in indices]),
        delta=mean(changes), higher=sum(v > 1e-12 for v in changes),
        equal=sum(abs(v) <= 1e-12 for v in changes), lower=sum(v < -1e-12 for v in changes),
        unavailable_without=sum(v is None for v in left), unavailable_with=sum(v is None for v in right),
        both_unavailable=sum(a is None and b is None for a, b in zip(left, right)))
    if inference:
        result["participant_cluster"] = cluster_stats(changes, [pairs[i]["case"]["participant_id"] for i in indices])
        result["task_pair_cluster_sensitivity"] = cluster_stats(changes, [str((pairs[i]["case"]["task_number"] - 1) % 8 + 1) for i in indices])
    return result


def holm(pvalues):
    adjusted, running = {}, 0.0
    for rank, (key, value) in enumerate(sorted(pvalues.items(), key=lambda item: item[1])):
        running = max(running, min(1.0, (len(pvalues) - rank) * value))
        adjusted[key] = running
    return adjusted


def summarize(pairs):
    result = {"overall": {m: contrast(pairs, m, True) for m in METRICS},
              "by_question": {}, "sensitivities": {}, "answer_words": {}}
    for q in range(1, 6):
        group = [p for p in pairs if p["case"]["question_index"] == q]
        result["by_question"][str(q)] = {m: contrast(group, m) for m in METRICS}
    for label, predicate in {
        "exclude_outcome_question_Q4": lambda c: c["question_index"] != 4,
        "decision_questions_Q2_Q3_Q5": lambda c: c["question_index"] in (2, 3, 5),
        "failure_scenarios": lambda c: c["task_number"] <= 8,
        "success_scenarios": lambda c: c["task_number"] > 8,
    }.items():
        group = [p for p in pairs if predicate(p["case"])]
        result["sensitivities"][label] = {m: contrast(group, m, True) for m in METRICS}
    for arm in ("without", "with_memory"):
        result["answer_words"][arm] = mean([len(p[arm]["answer"]["answer"].split()) for p in pairs])
    return result


