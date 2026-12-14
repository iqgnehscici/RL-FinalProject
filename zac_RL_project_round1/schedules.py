from dataclasses import dataclass
from itertools import product
import random

COMM_U = .25
STEPS = 20


@dataclass(frozen=True)
class Move:
    target: int
    members: tuple


def price(members, costs, comm=COMM_U):
    return sum(costs[i] for i in members) + max(0, len(members) - 1) * comm


def legal(action_cost, budget_left, reserve):
    return action_cost <= budget_left - reserve + 1e-9


def assert_budget(sequence, costs, budget, comm=COMM_U):
    start = 0
    balance = budget
    charges = [price(move.members, costs, comm) for move in sequence]
    reserved = sum(charges)
    for move, charge in zip(sequence, charges):
        if not start < move.target <= STEPS:
            raise ValueError(f'Invalid transition {start} to {move.target}')
        if len(set(move.members)) != len(move.members) or len(move.members) > 3:
            raise ValueError(f'Invalid model set {move.members}')
        if not legal(charge, balance, reserved - charge):
            raise ValueError(f'Over-budget transition at step {start}: {charges}')
        balance -= charge
        reserved -= charge
        start = move.target
    if start != STEPS or len(sequence) > STEPS:
        raise ValueError('Schedule must reach the end in at most 20 DDIM updates')
    return budget - balance


def segments(bounds, options):
    trace = []
    slot = 0
    for count, members in zip(bounds, options):
        for _ in range(count):
            slot += 1
            trace.append(Move(slot, tuple(members)))
    return tuple(trace)


def split_segments(options, counts=(2, 3, 3, 1, 1)):
    trace = []
    slot = 0
    # Each of the ten macro intervals uses two actual DDIM updates.
    for loops, pair in zip(counts, options):
        for _ in range(loops):
            for member in pair:
                slot += 1
                trace.append(Move(slot, (member,)))
    return tuple(trace)

def serialise(seq):
    return [{'to': move.target, 'members': list(move.members)} for move in seq]


def restore(seq):
    return tuple(Move(row['to'], tuple(row['members'])) for row in seq)


def library(costs, big_u, mode):
    n = len(costs)
    if n < 3:
        raise ValueError('At least 3 distinct models required')
    solos = [(i,) for i in range(n)]
    cyclic_pairs = [tuple(sorted((i, (i + 1) % n))) for i in range(n)]
    tris = [tuple(sorted((i, (i+1) % n, (i+2) % n))) for i in range(n)]
    rng = random.Random(2026)
    if mode == 'q1':
        # Cover a 5-segment cross-product, with a one-update terminal segment for
        # efficient shared-prefix inference. Keep uniform and alternate-boundary anchors.
        repeats = [solos[:3], solos[1:] if n == 4 else solos,
                   solos[::2], solos[:3], solos]
        rows = [segments((5, 5, 5, 4, 1), combo) for combo in product(*repeats)]
        rows.extend(segments((5, 5, 5, 5), (op,)*4) for op in solos)
        for bounds in ((5, 5, 5, 5), (2, 4, 6, 8), (8, 6, 4, 2)):
            rows.extend(segments(bounds, [rng.choice(solos) for _ in bounds]) for _ in range(7))
        budget = big_u * 20
    elif mode == 'q2_avg':
        mixed = list(dict.fromkeys(cyclic_pairs + tris))
        q2_options = [mixed[:3], mixed[2:5], mixed[-2:], mixed[1:4], mixed[-4:]]
        rows = [segments((5, 5, 5, 4, 1), combo) for combo in product(*q2_options)]
        rows.extend(segments((5, 5, 5, 5), (op,) * 4) for op in mixed)
        budget = big_u * 20
    elif mode == 'q2_split':
        shifted = [(i, (i + 1) % n) for i in range(n)]
        reverse = [pair[::-1] for pair in shifted]
        choices = [shifted[:3], shifted[-3:], reverse[:2], reverse[-3:], shifted]
        rows = [split_segments(combo) for combo in product(*choices)]
        rows.extend(split_segments((pair,) * 5) for pair in shifted + reverse)
        budget = big_u * 20
    elif mode in ('q3_10','q3_5'):
        budget = big_u * (10 if mode == 'q3_10' else 5)
        # All Q3 schedules have 20 physical updates. Reuse the whole Q1 library,
        # plus affordable multi-operator paths spanning different noise ranges.
        q1, _ = library(costs, big_u, 'q1')
        rows = list(q1)
        options = [[solos[0], cyclic_pairs[0]], [solos[1], cyclic_pairs[1]],
                   [solos[2], cyclic_pairs[2]],
                   [solos[-1], cyclic_pairs[-1]], solos + cyclic_pairs]
        if mode == 'q3_10':
            options[0].append(tris[0])
            options[1].append(tris[1])
            options[3].append(tris[2])
            options[4] = cyclic_pairs + tris
        for combination in product(*options):
            trace = segments((5, 5, 5, 4, 1), combination)
            try:
                assert_budget(trace, costs, budget)
            except ValueError:
                continue
            rows.append(trace)
        for k in range(n):
            rows.append(tuple(Move(slot, (k,) if slot % 4 else ()) for slot in range(1, STEPS+1)))
    else:
        raise ValueError(mode)
    deduplicated = list(dict.fromkeys(rows))
    for schedule in deduplicated:
        assert_budget(schedule, costs, budget)
    if len(deduplicated) < 200:
        # A reduced 3-model pool gets additional legal schedules by moving segment boundaries.
        for counts in ((4, 5, 5, 6), (6, 5, 5, 4), (3, 6, 4, 7)):
            for combo in product(solos, repeat=4):
                value = segments(counts, combo)
                try:
                    assert_budget(value, costs, budget)
                except ValueError:
                    continue
                if value not in deduplicated:
                    deduplicated.append(value)
        if mode.startswith('q2') and len(costs) < 4:
            raise RuntimeError('A reduced pool needs a mode-specific Q2 schedule set.')
    return deduplicated, budget
