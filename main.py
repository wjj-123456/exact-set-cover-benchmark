import os
import sys


def solve_one(universe_size, masks):
    full = (1 << universe_size) - 1
    masks = list({m for m in masks if m})
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    if full in masks:
        return 1

    def prune_dominated(ms):
        ms.sort(key=lambda m: -m.bit_count())
        kept = []
        for m in ms:
            for big in kept:
                if m & ~big == 0:
                    break
            else:
                kept.append(m)
        return kept

    masks = prune_dominated(masks)
    offset = 0
    uncovered = full

    # Take essential subsets (sole cover of some uncovered element).
    while True:
        counts = [0] * universe_size
        owner = [-1] * universe_size
        for idx, m in enumerate(masks):
            rest = m & uncovered
            while rest:
                low = rest & -rest
                e = low.bit_length() - 1
                counts[e] += 1
                owner[e] = idx
                rest ^= low
        essential = -1
        rest = uncovered
        while rest:
            low = rest & -rest
            e = low.bit_length() - 1
            if counts[e] == 1:
                essential = owner[e]
                break
            rest ^= low
        if essential < 0:
            break
        offset += 1
        uncovered &= ~masks[essential]
        if not uncovered:
            return offset
        masks = prune_dominated(
            list({m & uncovered for i, m in enumerate(masks)
                  if i != essential and m & uncovered}))

    # Renumber the still-uncovered elements by increasing degree, so the
    # lowest set bit is always a hardest-to-cover element.
    elements = []
    rest = uncovered
    while rest:
        low = rest & -rest
        elements.append(low.bit_length() - 1)
        rest ^= low
    degree = {e: 0 for e in elements}
    for m in masks:
        rest = m
        while rest:
            low = rest & -rest
            degree[low.bit_length() - 1] += 1
            rest ^= low
    elements.sort(key=lambda e: degree[e])
    remap = {e: i for i, e in enumerate(elements)}
    n = len(elements)
    new_masks = []
    for m in masks:
        nm = 0
        rest = m
        while rest:
            low = rest & -rest
            nm |= 1 << remap[low.bit_length() - 1]
            rest ^= low
        new_masks.append(nm)
    masks = prune_dominated(list(set(new_masks)))
    full = (1 << n) - 1

    elem_options = [[] for _ in range(n)]
    conflict = [0] * n
    for m in masks:
        rest = m
        while rest:
            low = rest & -rest
            e = low.bit_length() - 1
            elem_options[e].append(m)
            conflict[e] |= m
            rest ^= low
    for options in elem_options:
        options.sort(key=lambda m: -m.bit_count())

    # Size bound by number of uncovered elements: the t largest subsets
    # together hold prefix[t] elements.
    sizes = sorted((m.bit_count() for m in masks), reverse=True)
    prefix = [0]
    for s in sizes:
        prefix.append(prefix[-1] + s)
    bound_by_bits = [0] * (n + 1)
    t = 0
    for bits in range(n + 1):
        while prefix[t] < bits:
            t += 1
        bound_by_bits[bits] = t

    def packing_bound(unc, limit):
        bound = 0
        while unc:
            e = (unc & -unc).bit_length() - 1
            bound += 1
            if bound > limit:
                return bound
            unc &= ~conflict[e]
        return bound

    # Greedy upper bound.
    unc = full
    greedy = 0
    while unc:
        best = max(masks, key=lambda m: (m & unc).bit_count())
        unc &= ~best
        greedy += 1

    lower = bound_by_bits[n]
    packed = packing_bound(full, greedy)
    if packed > lower:
        lower = packed
    if lower >= greedy:
        return offset + greedy

    failed = {}
    options_of = elem_options
    conflict_of = conflict
    bound_of = bound_by_bits

    def can_cover(unc, k):
        while True:
            if not unc:
                return True
            if k <= 0:
                return False
            if bound_of[unc.bit_count()] > k:
                return False
            # Packing bound with early stop.
            rest = unc
            bound = 0
            while rest:
                e = (rest & -rest).bit_length() - 1
                bound += 1
                if bound > k:
                    return False
                rest &= ~conflict_of[e]
            if failed.get(unc, -1) >= k:
                return False
            # Branch on the lowest-degree uncovered element (the lowest
            # set bit after renumbering).
            branch = options_of[(unc & -unc).bit_length() - 1]
            if k == 1:
                # One subset must cover everything left, and it must
                # cover the branch element, so only branch options count.
                return any(m & unc == unc for m in branch)
            # Non-dominated gains, largest first.
            gains = []
            for m in branch:
                g = m & unc
                for other in gains:
                    if g & ~other == 0:
                        break
                else:
                    gains = [o for o in gains if o & ~g != 0]
                    gains.append(g)
            if len(gains) == 1:
                unc &= ~gains[0]
                k -= 1
                continue
            for g in gains:
                if can_cover(unc & ~g, k - 1):
                    return True
            if failed.get(unc, -1) < k:
                failed[unc] = k
            return False

    for k in range(lower, greedy):
        if can_cover(full, k):
            return offset + k
    return offset + greedy


def solve_text(text):
    nums = list(map(int, text.split()))
    if not nums:
        return ""
    pos = 1
    answers = []
    for _ in range(nums[0]):
        u = nums[pos]
        m = nums[pos + 1]
        pos += 2
        masks = []
        for _ in range(m):
            k = nums[pos]
            pos += 1
            mask = 0
            for _ in range(k):
                mask |= 1 << nums[pos]
                pos += 1
            masks.append(mask)
        answers.append(str(solve_one(u, masks)))
    return "\n".join(answers) + "\n"


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = []
    if os.path.isdir(input_dir):
        names = sorted(n for n in os.listdir(input_dir) if n.endswith(".in"))
    if names:
        os.makedirs(output_dir, exist_ok=True)
        for name in names:
            with open(os.path.join(input_dir, name), encoding="utf-8") as fh:
                result = solve_text(fh.read())
            with open(os.path.join(output_dir, name[:-3] + ".out"),
                      "w", encoding="utf-8") as fh:
                fh.write(result)
    else:
        sys.stdout.write(solve_text(sys.stdin.read()))


if __name__ == "__main__":
    main()
