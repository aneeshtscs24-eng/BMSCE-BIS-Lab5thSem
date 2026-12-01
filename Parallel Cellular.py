import math
import os
from concurrent.futures import ProcessPoolExecutor

def _process_chunk(args):
    start_v, end_v, in_row_ptr, in_col_ind, in_weights, dist_curr = args
    chunk_results = []
    local_changed = False
    for v in range(start_v, end_v):
        best_dist = dist_curr[v]
        for edge_idx in range(in_row_ptr[v], in_row_ptr[v + 1]):
            u = in_col_ind[edge_idx]
            w = in_weights[edge_idx]
            candidate = dist_curr[u] + w
            if candidate < best_dist:
                best_dist = candidate
        chunk_results.append(best_dist)
        if best_dist < dist_curr[v]:
            local_changed = True
    return start_v, chunk_results, local_changed
    
def solve_sssp_multicore(in_row_ptr, in_col_ind, in_weights, source, num_workers=None):
    n = len(in_row_ptr) - 1
    num_workers = num_workers or os.cpu_count() or 1
    dist_curr = [math.inf] * n
    dist_curr[source] = 0.0
    dist_next = dist_curr[:]
    chunk_size = max(1, (n + num_workers - 1) // num_workers)
    ranges = [
        (i, min(i + chunk_size, n))
        for i in range(0, n, chunk_size)
    ]
    steps = 0
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        while True:
            steps += 1
            changed = False
            tasks = [
                (start_v, end_v, in_row_ptr, in_col_ind, in_weights, dist_curr)
                for start_v, end_v in ranges
            ]
            for start_v, chunk_results, local_changed in executor.map(_process_chunk, tasks):
                dist_next[start_v : start_v + len(chunk_results)] = chunk_results
                if local_changed:
                    changed = True
            dist_curr, dist_next = dist_next, dist_curr
            if not changed or steps >= n:
                break
    return dist_curr, steps

if __name__ == "__main__":
    in_row_ptr = [0, 0, 1, 3, 5, 6]
    in_col_ind = [0, 0, 1, 1, 2, 3]
    in_weights = [2.0, 5.0, 1.0, 4.0, 1.0, 3.0]
    distances, total_steps = solve_sssp_multicore(in_row_ptr, in_col_ind, in_weights, source=0)
    print(f"Converged in {total_steps} synchronous steps.")
    for node, d in enumerate(distances):
        print(f"Node 0 -> Node {node}: {d}")