import random

FUNCTIONS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a / b if abs(b) > 1e-6 else 1.0,
    "min": lambda a, b: min(a, b),
    "max": lambda a, b: max(a, b),
}
TERMINALS = ["g", "q", "d"]


class GEPPolicy:
    def __init__(self, head_len=5, genes=None):
        self.head_len = head_len
        self.tail_len = head_len + 1
        self.length = self.head_len + self.tail_len
        if genes:
            self.genes = genes
        else:
            head = [random.choice(list(FUNCTIONS.keys()) + TERMINALS) for _ in range(self.head_len)]
            tail = [random.choice(TERMINALS) for _ in range(self.tail_len)]
            self.genes = head + tail

    def score_neighbor(self, g, q, d):
        env = {"g": g, "q": q, "d": d}
        nodes = [self.genes[0]]
        idx, cursor = 1, 0
        while cursor < len(nodes):
            if nodes[cursor] in FUNCTIONS:
                nodes.extend([self.genes[idx], self.genes[idx + 1]])
                idx += 2
            cursor += 1

        values = [0.0] * len(nodes)
        child_ptr = len(nodes) - 1
        for i in range(len(nodes) - 1, -1, -1):
            sym = nodes[i]
            if sym in TERMINALS:
                values[i] = env[sym]
            else:
                r_val = values[child_ptr]
                l_val = values[child_ptr - 1]
                child_ptr -= 2
                values[i] = FUNCTIONS[sym](l_val, r_val)
        return values[0]

    def formula(self):
        children = {}
        nodes, nxt, cur = [0], 1, 0
        while cur < len(nodes):
            if self.genes[nodes[cur]] in FUNCTIONS:
                children[nodes[cur]] = (nxt, nxt + 1)
                nodes.extend([nxt, nxt + 1])
                nxt += 2
            cur += 1

        def render(i):
            sym = self.genes[i]
            if sym in TERMINALS:
                return sym
            l, r = children[i]
            return f"({render(l)} {sym} {render(r)})"

        return render(0)


COORDS = {
    0: (0, 2), 1: (2, 4), 2: (2, 0),
    3: (5, 4), 4: (5, 2), 5: (5, 0),
    6: (8, 2)
}

NETWORK = {
    0: [(1, 2.0, 0.2), (2, 2.5, 0.1)],
    1: [(0, 2.0, 0.2), (3, 1.0, 0.95), (4, 2.0, 0.1)],
    2: [(0, 2.5, 0.1), (4, 2.5, 0.2), (5, 2.0, 0.1)],
    3: [(1, 1.0, 0.95), (6, 1.0, 0.95)],
    4: [(1, 2.0, 0.1), (2, 2.5, 0.2), (6, 2.0, 0.1)],
    5: [(2, 2.0, 0.1), (6, 2.5, 0.1)],
    6: []
}


def dist_to_target(u, target):
    x1, y1 = COORDS[u]
    x2, y2 = COORDS[target]
    return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5


def simulate_packet_routing(policy, source=0, target=6, max_ttl=10):
    curr = source
    visited = {source}
    path = [source]
    total_latency = 0.0

    for _ in range(max_ttl):
        if curr == target:
            return True, path, total_latency

        neighbors = NETWORK[curr]
        if not neighbors:
            break

        best_next = None
        best_score = float("inf")
        best_edge_cost = 0.0

        for nbr, delay, queue in neighbors:
            if nbr in visited:
                continue
            g = dist_to_target(nbr, target)
            score = policy.score_neighbor(g=g, q=queue, d=delay)
            if score < best_score:
                best_score = score
                best_next = nbr
                best_edge_cost = delay + (queue * 15.0)

        if best_next is None:
            break

        visited.add(best_next)
        path.append(best_next)
        total_latency += best_edge_cost
        curr = best_next

    return (curr == target), path, total_latency


def fitness(policy):
    total_score = 0.0
    for src in [0, 1, 2, 4, 5]:
        delivered, path, latency = simulate_packet_routing(policy, source=src, target=6)
        if delivered:
            total_score += 100.0 - latency
        else:
            total_score -= 50.0
    return total_score


random.seed(7)
population = [GEPPolicy(head_len=4) for _ in range(100)]

for gen in range(80):
    population.sort(key=fitness, reverse=True)
    next_pop = population[:5]
    while len(next_pop) < len(population):
        p1, p2 = random.choices(population[:25], k=2)
        pt = random.randint(1, p1.length - 1)
        child_genes = p1.genes[:pt] + p2.genes[pt:]
        for i in range(len(child_genes)):
            if random.random() < 0.12:
                child_genes[i] = (
                    random.choice(list(FUNCTIONS.keys()) + TERMINALS)
                    if i < p1.head_len
                    else random.choice(TERMINALS)
                )
        next_pop.append(GEPPolicy(p1.head_len, child_genes))
    population = next_pop

champion = max(population, key=fitness)
delivered, route, latency = simulate_packet_routing(champion, source=0, target=6)

print(f"Evolved Forwarding Formula : {champion.formula()}")
print(f"Packet Delivered (0 -> 6)  : {delivered}")
print(f"Chosen Route               : {' -> '.join(map(str, route))}")
print(f"Total End-to-End Latency   : {latency:.2f} ms")