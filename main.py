"""Exact 0/1 knapsack, fastest exact method per case.

Reads the single batch file in /input and writes answers to /output.
Per case it first tries branch and bound with a fractional-knapsack
bound under a node budget (near-instant on uncorrelated data), and
falls back, by estimated cost, to one of:
  * all usable items fit -> their total value,
  * a DP over capacities, packed into one big integer (SWAR): every
    capacity's best value is a field of k bits with a guard bit, so one
    item transition is a shift, an add and a parallel max, all in C,
  * the same packed DP over values (field = least weight for a value),
  * meet in the middle for few items with huge weights and values,
  * a Pareto-frontier merge as a fallback for anything else.
Highly correlated weight/value data (where the bound is weak) and
tiny-value data skip branch and bound entirely.
"""
import os
import sys


def packed_capacity(items, cap, total_v, max_v):
    # Field i holds dp[cap - i] + max_v.  The offset makes the
    # shifted-in tail fields (candidate = v <= max_v <= every stored
    # field) lose the parallel max, so no tail mask is needed, and
    # shifting right drops overflow fields for free.
    k = (total_v + max_v).bit_length() + 1
    rep = ((1 << (k * (cap + 1))) - 1) // ((1 << k) - 1)
    guard = rep << (k - 1)
    dp = max_v * rep
    km1 = k - 1
    for w, v in items:
        cand = (dp >> (w * k)) + v * rep
        # diff's guard bit is set exactly where dp >= cand, and its
        # low field bits there hold dp - cand; expand the guard to a
        # field mask and add back only where dp wins.
        diff = (dp | guard) - cand
        g = diff & guard
        dp = cand + (diff & (g - (g >> km1)))
    return (dp & ((1 << km1) - 1)) - max_v


def packed_value(items, cap, total_v, max_w):
    # Field i holds the least weight achieving value total_v - i,
    # capped at cap + 1 (unreachable / too heavy).  k leaves room for
    # a candidate of cap + 1 + max_w without carrying to the next field.
    k = (cap + 1 + max_w).bit_length() + 1
    rep = ((1 << (k * (total_v + 1))) - 1) // ((1 << k) - 1)
    guard = rep << (k - 1)
    inf = cap + 1
    dp = inf * rep - (inf << (total_v * k))
    km1 = k - 1
    masks = {}
    for w, v in items:
        pair = masks.get(v)
        if pair is None:
            keep = (1 << (k * (total_v - v + 1))) - 1
            pair = (keep, inf * (rep - keep // ((1 << k) - 1)))
            masks[v] = pair
        keep, tail_inf = pair
        cand = ((dp >> (v * k)) + w * rep) & keep | tail_inf
        # Parallel min: diff's guard bit is set where dp >= cand and
        # its low bits there hold dp - cand; subtract that back.
        diff = (dp | guard) - cand
        g = diff & guard
        dp -= diff & (g - (g >> km1))
    # Guard bit set exactly where dp value <= cap; the highest such
    # value is the lowest set guard field.
    g = ((cap * rep | guard) - dp) & guard
    return total_v - ((g & -g).bit_length() - 1) // k


def branch_and_bound(items, cap, budget):
    """Exact DFS with fractional bound; None if the budget runs out."""
    from bisect import bisect_right
    from itertools import accumulate

    decorated = [(v / w, w, v) for w, v in items]
    decorated.sort(reverse=True)
    _, ws, vs = zip(*decorated)
    n = len(ws)
    pw = list(accumulate(ws, initial=0))
    pv = list(accumulate(vs, initial=0))
    # Greedy incumbent in ratio order.
    best = 0
    room = cap
    for w, v in zip(ws, vs):
        if w <= room:
            room -= w
            best += v
    nodes = 0
    stack = [(0, 0, 0)]
    while stack:
        i, cw, cv = stack.pop()
        nodes += 1
        if nodes > budget:
            return None
        if cv > best:
            best = cv
        if i == n:
            continue
        rem = cap - cw
        j = bisect_right(pw, pw[i] + rem, i, n + 1) - 1
        bound = cv + pv[j] - pv[i]
        if j < n:
            bound += (rem - (pw[j] - pw[i])) * vs[j] // ws[j]
        if bound <= best:
            continue
        stack.append((i + 1, cw, cv))
        w = ws[i]
        if w <= rem:
            stack.append((i + 1, cw + w, cv + vs[i]))
    return best


def meet_in_middle(items, cap, total_v):
    from bisect import bisect_right

    items.sort(reverse=True)
    shift = total_v.bit_length()
    vmask = (1 << shift) - 1
    limit = ((cap + 1) << shift) - 1
    half = len(items) // 2
    frontiers = []
    for part in (items[:half], items[half:]):
        subsets = [0]
        for w, v in part:
            key = (w << shift) | v
            subsets += [y for x in subsets if (y := x + key) <= limit]
        subsets.sort()
        weights = []
        values = []
        best = -1
        for x in subsets:
            v = x & vmask
            if v > best:
                best = v
                weights.append(x >> shift)
                values.append(v)
        frontiers.append((weights, values))
    (aw, av), (bw, bv) = frontiers
    ans = 0
    for wa, va in zip(aw, av):
        cand = va + bv[bisect_right(bw, cap - wa) - 1]
        if cand > ans:
            ans = cand
    return ans


def frontier(items, cap, total_v):
    # Exact fallback: keep every nondominated (weight, value) pair,
    # encoded as one integer, merging in one item at a time.
    shift = total_v.bit_length()
    vmask = (1 << shift) - 1
    limit = ((cap + 1) << shift) - 1
    pairs = [0]
    for w, v in items:
        key = (w << shift) | v
        merged = sorted(pairs + [y for x in pairs
                                  if (y := x + key) <= limit])
        pairs = []
        best = -1
        for x in merged:
            v = x & vmask
            if v > best:
                best = v
                pairs.append(x)
    return pairs[-1] & vmask


def prune_by_weight(items, cap):
    # Of one weight, only the cap // w most valuable can ever be taken.
    if cap <= 100_000:
        by_weight = [[] for _ in range(cap + 1)]
        for w, v in items:
            by_weight[w].append(v)
        groups = [(w, values) for w, values in enumerate(by_weight) if values]
    else:
        grouped = {}
        for w, v in items:
            group = grouped.get(w)
            if group is None:
                grouped[w] = [v]
            else:
                group.append(v)
        groups = grouped.items()
    pruned = []
    for w, values in groups:
        keep = cap // w
        if len(values) > keep:
            values.sort(reverse=True)
            del values[keep:]
        pruned.extend((w, v) for v in values)
    return pruned


def prune_by_value(items, cap):
    # Of one value, only the lightest few that can fit together matter.
    groups = {}
    for w, v in items:
        group = groups.get(v)
        if group is None:
            groups[v] = [w]
        else:
            group.append(w)
    pruned = []
    for v, weights in groups.items():
        weights.sort()
        used = 0
        for w in weights:
            used += w
            if used > cap:
                break
            pruned.append((w, v))
    return pruned


def solve(weights, values, cap):
    if cap == 0 or not weights:
        return 0
    total_v = sum(values)
    if total_v == 0:
        return 0
    max_w = max(weights)
    if max_w <= cap:
        if sum(weights) <= cap:
            return total_v
        if min(values) > 0:
            items = list(zip(weights, values))
        else:
            items = [(w, v) for w, v in zip(weights, values) if v]
        max_v = max(values)
    else:
        items = [(w, v) for w, v in zip(weights, values) if w <= cap and v]
        if not items:
            return 0
        ws, vs = zip(*items)
        if sum(ws) <= cap:
            return sum(vs)
        total_v = sum(vs)
        max_v = max(vs)
        max_w = max(ws)
    n = len(items)
    if n == 1:
        return items[0][1]
    # Estimated packed-DP work: items x packed bits.
    cap_bits = (cap + 1) * ((total_v + max_v).bit_length() + 1)
    val_bits = (total_v + 1) * ((cap + 1 + max_w).bit_length() + 1)
    use_mitm = n <= 36 and (1 << (n // 2 + 1)) * 160 < n * min(cap_bits, val_bits)
    if not use_mitm:
        if cap_bits <= val_bits:
            if n > 6 * (cap + 1) and cap <= 4_000_000:
                items = prune_by_weight(items, cap)
                n = len(items)
            fallback_units = n * cap_bits
        else:
            if n > 6 * (total_v + 1) and total_v <= 4_000_000:
                items = prune_by_value(items, cap)
                n = len(items)
                total_v = sum(v for _, v in items)
                val_bits = (total_v + 1) * ((cap + 1 + max_w).bit_length() + 1)
            fallback_units = n * val_bits
    else:
        fallback_units = (1 << (n // 2)) * 2_000_000
    # Branch and bound first when the fallback is costly enough to
    # justify it, values are not tiny, and weight/value are not so
    # correlated that the fractional bound goes weak.
    if n >= 16 and fallback_units > 1_000_000 and total_v > 8 * n:
        sw = sum(w for w, _ in items)
        sww = sum(w * w for w, _ in items)
        swv = sum(w * v for w, v in items)
        svv = sum(v * v for _, v in items)
        cov = n * swv - sw * total_v
        var_w = n * sww - sw * sw
        var_v = n * svv - total_v * total_v
        if cov <= 0 or cov * cov * 100 <= 81 * var_w * var_v:
            budget = min(25_000, max(1_000, fallback_units // 1_500_000))
            ans = branch_and_bound(items, cap, budget)
            if ans is not None:
                return ans
    if use_mitm:
        return meet_in_middle(items, cap, total_v)
    if cap_bits <= val_bits:
        if cap > 4_000_000:
            return frontier(items, cap, total_v)
        return packed_capacity(items, cap, total_v, max_v)
    if total_v > 4_000_000:
        return frontier(items, cap, total_v)
    return packed_value(items, cap, total_v, max_w)


def main():
    if len(sys.argv) > 2:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        name = os.listdir("/input")[0]
        in_path = "/input/" + name
        out_path = "/output/" + name[:-3] + ".out" if name.endswith(".in") \
            else "/output/" + name + ".out"
    with open(in_path, "rb") as fh:
        nums = list(map(int, fh.read().split()))
    if not nums:
        answers = []
    else:
        answers = []
        pos = 1
        for _ in range(nums[0]):
            n = nums[pos]
            cap = nums[pos + 1]
            pos += 2
            end = pos + 2 * n
            answers.append(str(solve(nums[pos:end:2], nums[pos + 1:end:2], cap)))
            pos = end
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write("\n".join(answers))
        if answers:
            fh.write("\n")


if __name__ == "__main__":
    main()
