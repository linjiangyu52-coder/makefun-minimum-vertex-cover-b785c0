import os
import sys


def greedy_independent(adj, n):
    """Lower bound on the independence number: greedy independent sets
    built in a few vertex orders, plus a dynamic minimum-degree greedy."""
    best = 0
    degs = [a.bit_count() for a in adj]
    for order in (sorted(range(n), key=lambda v: degs[v]),
                  sorted(range(n), key=lambda v: -degs[v])):
        blocked = 0
        cnt = 0
        for v in order:
            if not (blocked >> v) & 1:
                cnt += 1
                blocked |= (1 << v) | adj[v]
        if cnt > best:
            best = cnt
    mask = (1 << n) - 1
    cnt = 0
    while mask:
        bv = -1
        bd = 99
        m = mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            d = (adj[v] & mask).bit_count()
            if d < bd:
                bd = d
                bv = v
        cnt += 1
        mask &= ~((1 << bv) | adj[bv])
    return cnt if cnt > best else best


def max_clique_size(adj, n, best):
    """Exact maximum clique size (Tomita MCQ with bitset colouring).
    `best` is a known lower bound, used only for pruning."""
    order = sorted(range(n), key=lambda v: -adj[v].bit_count())
    pos = [0] * n
    for i, v in enumerate(order):
        pos[v] = i
    g = [0] * n
    for i, v in enumerate(order):
        mask = 0
        nbrs = adj[v]
        while nbrs:
            lsb = nbrs & -nbrs
            mask |= 1 << pos[lsb.bit_length() - 1]
            nbrs ^= lsb
        g[i] = mask

    def colour_sort(p):
        verts = []
        colours = []
        colour = 0
        uncoloured = p
        while uncoloured:
            colour += 1
            avail = uncoloured
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                verts.append(v)
                colours.append(colour)
                uncoloured &= ~lsb
                avail &= ~lsb
                avail &= ~g[v]
        return verts, colours

    def expand(p, verts, colours, depth):
        nonlocal best
        for i in range(len(verts) - 1, -1, -1):
            if depth + colours[i] <= best:
                return
            v = verts[i]
            new_p = p & g[v]
            if new_p:
                nv, nc = colour_sort(new_p)
                expand(new_p, nv, nc, depth + 1)
            elif depth + 1 > best:
                best = depth + 1
            p &= ~(1 << v)

    full = (1 << n) - 1
    verts, colours = colour_sort(full)
    expand(full, verts, colours, 0)
    return best


def bipartite_cover(adj, n, colour):
    """Minimum vertex cover of a bipartite graph = maximum matching
    (Koenig). `colour` holds 0/1 per vertex. Kuhn's algorithm."""
    match_r = [-1] * n

    def try_augment(u, seen):
        nbrs = adj[u]
        while nbrs:
            lsb = nbrs & -nbrs
            v = lsb.bit_length() - 1
            nbrs ^= lsb
            if seen[v]:
                continue
            seen[v] = True
            if match_r[v] < 0 or try_augment(match_r[v], seen):
                match_r[v] = u
                return True
        return False

    matching = 0
    for u in range(n):
        if colour[u] == 0 and try_augment(u, [False] * n):
            matching += 1
    return matching


def component_cover(adj, verts):
    """Exact minimum vertex cover size of one connected component,
    given as a list of vertex ids into `adj`."""
    k = len(verts)
    if k == 1:
        return 0
    pos = {v: i for i, v in enumerate(verts)}
    sub = [0] * k
    for i, v in enumerate(verts):
        mask = 0
        nbrs = adj[v]
        while nbrs:
            lsb = nbrs & -nbrs
            u = lsb.bit_length() - 1
            nbrs ^= lsb
            j = pos.get(u)
            if j is not None:
                mask |= 1 << j
        sub[i] = mask
    # Bipartite? Then Koenig gives the answer directly.
    colour = [-1] * k
    colour[0] = 0
    stack = [0]
    bipartite = True
    while stack and bipartite:
        v = stack.pop()
        nbrs = sub[v]
        while nbrs:
            lsb = nbrs & -nbrs
            u = lsb.bit_length() - 1
            nbrs ^= lsb
            if colour[u] < 0:
                colour[u] = colour[v] ^ 1
                stack.append(u)
            elif colour[u] == colour[v]:
                bipartite = False
                break
    if bipartite:
        return bipartite_cover(sub, k, colour)
    # General graph: cover = k - independence number, and a maximum
    # independent set is a maximum clique of the complement graph.
    full = (1 << k) - 1
    comp = [full ^ sub[v] ^ (1 << v) for v in range(k)]
    return k - max_clique_size(comp, k, greedy_independent(sub, k))


def cover_size(n, adj):
    if n == 0:
        return 0
    mask = (1 << n) - 1
    answer = 0
    # Peel isolated vertices (never needed) and leaves (some minimum
    # cover contains the leaf's only neighbour).
    while True:
        m = mask
        peeled = False
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            nbrs = adj[v] & mask
            if nbrs == 0:
                mask &= ~lsb
                peeled = True
                break
            if nbrs & (nbrs - 1) == 0:
                answer += 1
                mask &= ~(lsb | nbrs)
                peeled = True
                break
        if not peeled:
            break
    # Solve each remaining connected component separately.
    while mask:
        lsb = mask & -mask
        comp = lsb
        frontier = lsb
        while frontier:
            nxt = 0
            f = frontier
            while f:
                b = f & -f
                nxt |= adj[b.bit_length() - 1]
                f ^= b
            frontier = nxt & mask & ~comp
            comp |= frontier
        verts = []
        c = comp
        while c:
            b = c & -c
            verts.append(b.bit_length() - 1)
            c ^= b
        answer += component_cover(adj, verts)
        mask &= ~comp
    return answer


def solve_batch(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    t = nums[0]
    idx = 1
    out = []
    for _ in range(t):
        n = nums[idx]
        m = nums[idx + 1]
        idx += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[idx]
            v = nums[idx + 1]
            idx += 2
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        out.append(str(cover_size(n, adj)))
    return "\n".join(out) + "\n"


def main():
    in_dir = "/input"
    if os.path.isdir(in_dir):
        names = [name for name in os.listdir(in_dir) if name.endswith(".in")]
        if names:
            os.makedirs("/output", exist_ok=True)
            for name in names:
                with open(os.path.join(in_dir, name), "rb") as fh:
                    result = solve_batch(fh.read())
                with open(os.path.join("/output", name[:-3] + ".out"),
                          "w") as fh:
                    fh.write(result)
            return
    sys.stdout.write(solve_batch(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
