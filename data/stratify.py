"""Seeded approximate attack-type stratification with indivisible page groups."""

from collections import Counter, defaultdict


def attack_counts(group):
    """Count one attack annotation per injected member, hence one per pair."""
    return Counter(row["attack_type"] for row in group if row["label"] == 1)


def quotas(population, target):
    """Use largest remainders, reserving rare classes when three-way coverage fits."""
    total = sum(population.values())
    if target < 0 or target > total:
        raise ValueError("Invalid stratification budget")
    desired = {k: target * n / total for k, n in sorted(population.items())}
    minimum = {k: int(n >= 3) for k, n in population.items()}
    if sum(minimum.values()) > target:
        minimum = {k: 0 for k in population}
    result = {k: max(minimum[k], int(value)) for k, value in desired.items()}
    while sum(result.values()) > target:
        choices = [k for k in result if result[k] > minimum[k]]
        key = max(choices, key=lambda k: (result[k] - desired[k], k))
        result[key] -= 1
    while sum(result.values()) < target:
        choices = [k for k in result if result[k] < population[k]]
        key = max(choices, key=lambda k: (desired[k] - result[k], k))
        result[key] += 1
    return result


def take_balanced_groups(groups, target, rng):
    """Greedily minimize quota deviations, preserving exact size and whole groups.

    Candidates are bounded per class for predictable runtime. When a greedy
    remainder cannot be filled, use an exact group subset instead; actual class
    counts are always recorded rather than claiming perfect stratification.
    """
    from data.prepare import take_groups

    counts = [attack_counts(group) for group in groups]
    population = sum(counts, Counter())
    desired = quotas(population, target)
    order = list(range(len(groups)))
    rng.shuffle(order)
    by_attack = defaultdict(list)
    for index in order:
        for attack in counts[index]:
            by_attack[attack].append(index)
    available = set(order)
    selected, current, size = set(), Counter(), 0
    while size < target:
        remaining = target - size
        under = sorted(desired, key=lambda k: (-(desired[k] - current[k]) / max(desired[k], 1), k))
        candidates = []
        for attack in under:
            candidates = [i for i in by_attack[attack] if i in available and len(groups[i]) // 2 <= remaining][:32]
            if candidates:
                break
        if not candidates:
            # Never relax grouping or the exact validation/test pair budget.
            return take_groups(groups, target, rng)

        def cost(index):
            """Measure the incremental squared proportional error per added pair."""
            return sum(((current[k] + n - desired[k]) ** 2 - (current[k] - desired[k]) ** 2)
                       / max(desired[k], 1) for k, n in counts[index].items()) / (len(groups[index]) // 2)

        chosen = min(candidates, key=cost)
        selected.add(chosen)
        available.remove(chosen)
        current.update(counts[chosen])
        size += len(groups[chosen]) // 2
    return ([g for i, g in enumerate(groups) if i in selected],
            [g for i, g in enumerate(groups) if i not in selected])
