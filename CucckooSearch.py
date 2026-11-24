import math, random
NODES = [(0, 0, 0), (2, 4, 18), (5, 2, 24), (8, 6, 15), (6, 9, 20),
         (3, 8, 12), (9, 3, 22), (1, 7, 16), (7, 1, 14), (4, 5, 19)]
CAP, N = 50, len(NODES) - 1
dist = lambda a, b: math.hypot(NODES[a][0] - NODES[b][0], NODES[a][1] - NODES[b][1])
def routes_of(p):
    rs, r, load = [], [], 0
    for b in p:
        d = NODES[b][2]
        if load + d > CAP: rs.append(r); r, load = [b], d
        else: r.append(b); load += d
    return rs + ([r] if r else [])
def cost(p):
    return sum(dist(0, r[0]) + sum(dist(r[k], r[k+1]) for k in range(len(r)-1)) + dist(r[-1], 0) for r in routes_of(p))
def levy_k():
    u = random.gauss(0, 0.449)
    v = random.gauss(0, 1)
    return max(1, min(N // 2, round(abs(u) / (abs(v) ** (2 / 3)))))
def move(p, k):
    p = p[:]
    for _ in range(k):
        i, j = random.sample(range(N), 2)
        p[i], p[j] = p[j], p[i]
    return p
def cso(nests_n=25, iters=200, pa=0.25):
    bins = list(range(1, N + 1))
    nests = [random.sample(bins, N) for _ in range(nests_n)]
    costs = [cost(n) for n in nests]
    best = min(nests, key=cost)[:]
    for _ in range(iters):
        cand = move(nests[random.randrange(nests_n)], levy_k())
        j = random.randrange(nests_n)
        if cost(cand) < costs[j]: nests[j], costs[j] = cand, cost(cand)
        worst = sorted(range(nests_n), key=costs.__getitem__, reverse=True)[:max(1, int(pa * nests_n))]
        for idx in worst: nests[idx] = move(best, random.randint(1, 3)); costs[idx] = cost(nests[idx])
        best = min(nests + [best], key=cost)[:]
    return best, cost(best), routes_of(best)
random.seed(42)
perm, total, rs = cso()
print(f"Distance: {total:.2f} | Routes: {rs}")