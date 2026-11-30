"""TRACE at tiny budgets, with an explicit minimum-one projection allocation."""
from scripts.local.analysis_suite.train import AdapterActor


def allocate_counts(sizes, density, multipliers=None):
    assert multipliers is None, 'Tiny-budget allocation supports size-based quotas only'
    total = sum(sizes.values())
    budget = int(total * density)
    assert len(sizes) <= budget < total
    counts = {n: budget * size // total for n, size in sizes.items()}
    order = sorted(sizes, key=lambda n: (-(budget * sizes[n] % total), n))
    for name in order[:budget - sum(counts.values())]:
        counts[name] += 1
    # Preserve ordinary Hamilton allocation exactly whenever it is feasible.
    # Otherwise enforce the backend's one-coordinate-per-projection minimum,
    # removing excess seats from the most over-quota eligible projections.
    counts = {n: max(1, count) for n, count in counts.items()}
    while sum(counts.values()) > budget:
        name = min((n for n in sizes if counts[n] > 1),
                   key=lambda n: (-(counts[n] * total - budget * sizes[n]), n))
        counts[name] -= 1
    assert sum(counts.values()) == budget
    assert all(0 < counts[n] < sizes[n] for n in sizes)
    return counts


def main():
    from scripts.local.analysis_suite import train
    from scripts.local.analysis_suite.tiny_budget_train import TinyBudgetActor
    from slime.utils.arguments import parse_args
    train.AdapterActor = TinyBudgetActor
    train.main(parse_args())


class TinyBudgetActor(AdapterActor):
    def init(self, args, *a, **kw):
        from slime.backends.megatron_utils import delta_rl
        delta_rl.allocate_counts = allocate_counts
        return super().init(args, *a, **kw)


if __name__ == '__main__':
    from scripts.local.analysis_suite.tiny_budget_train import main as run
    run()
