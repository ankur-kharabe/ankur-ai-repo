"""Day 6 coding practice. Closed book, no AI help, no LeetCode tab, 25 minutes.
Patterns: graphs. BFS (breadth-first, a queue) and DFS (depth-first, a stack), plus topological order.
Write your code inside the functions, then run:  python day06/practice_day06.py
"""
from collections import deque  # allowed: deque is the queue for BFS
import heapq  # allowed


def count_blocked_zones(grid):
    """grid: list of strings, '#' = a blocked belt segment, '.' = free. Segments touching up, down, left
    or right form one zone. Return the number of zones.
    Example: ["##..", "#...", "..##"] -> 2
    Pattern: LeetCode 200 (Number of Islands). Must work on a 300 x 300 grid that is ALL '#':
    a recursive DFS hits Python's recursion limit there, so use a queue or your own stack."""
    # your code here (delete the raise line)
    if not grid:
        return 0
    rows=len(grid)
    cols=len(grid[0])
    visited=set()
    zones=0

    for r in range(rows):
        for c in range(cols):
            if grid[r][c] =="#" and (r,c) not in visited:
                zones=zones+1

                queue=deque()
                queue.append((r,c))
                visited.add((r,c))

                while queue:
                    row, col= queue.popleft()

                    neighbors=[(row -1,col),(row +1,col),(row,col-1),(row,col+1)]

                    for nr,nc in neighbors:
                        if(0<=nr<rows and 0<=nc < cols and grid[nr][nc]=="#" and (nr,nc) not in visited):
                            visited.add((nr,nc))
                            queue.append((nr,nc))
    return zones


def fewest_flights(routes, start, goal):
    """routes: list of (airport, airport) direct flights, usable in BOTH directions.
    Return the smallest number of flights from start to goal; 0 if start == goal; -1 if impossible.
    Example: [("VNO", "RIX"), ("RIX", "HEL"), ("VNO", "WAW"), ("WAW", "HEL"), ("HEL", "OSL")], "VNO", "OSL" -> 3
    Pattern: BFS on an unweighted graph (LeetCode 1971 / 127). Why BFS and not DFS?"""
    # your code here (delete the raise line)
    if start==goal:
        return 0
    graph={}

    for a,b in routes:
        if a not in graph:
            graph[a]=[]
        if b not in graph:
            graph[b]=[]
        graph[a].append(b)
        graph[b].append(a)
    queue=deque()
    queue.append((start,0))

    visited={start}

    while queue:
        airport, flights = queue.popleft()

        for next_airport in graph.get(airport,[]):
            if next_airport not in visited:
                new_flights=flights+1

                if next_airport==goal:
                    return new_flights

                visited.add(next_airport)
                queue.append((next_airport,new_flights))


    return -1


def job_order(jobs, after):
    """Nightly pipeline. jobs: list of job names. after: list of (a, b) meaning 'b runs after a'.
    Return an order that respects every rule; when several jobs are ready at once, take them
    alphabetically (so the answer is unique). Return None if the rules contain a cycle.
    Example: ["silver", "bronze", "gold", "report"], [("bronze", "silver"), ("silver", "gold"), ("silver", "report")]
             -> ["bronze", "silver", "gold", "report"]
    Pattern: topological sort, Kahn's algorithm with in-degrees (LeetCode 210). Hint: a heap of ready jobs."""
    # your code here (delete the raise line)
    graph = {job: [] for job in jobs}
    indegree = {job: 0 for job in jobs}

    for a, b in after:
        graph[a].append(b)
        indegree[b] += 1

    ready = []

    for job in jobs:
        if indegree[job] == 0:
            heapq.heappush(ready, job)

    result = []

    while ready:

        job = heapq.heappop(ready)
        result.append(job)

        for child in graph[job]:

            indegree[child] -= 1

            if indegree[child] == 0:
                heapq.heappush(ready, child)

    if len(result) != len(jobs):
        return None

    return result
    


def affected_downstream(after, broken):
    """Bonus. Same (a, b) rules as job_order. Job `broken` failed: return the sorted list of every job that
    depends on it directly or indirectly (not `broken` itself). This is lineage / impact analysis.
    Example: [("bronze", "silver"), ("silver", "gold"), ("silver", "report"), ("ref", "gold")], "silver"
             -> ["gold", "report"]
    Pattern: DFS or BFS from one node, with a visited set (cycles must not loop forever)."""
    # your code here (delete the raise line)
    
    graph = {}

    for a, b in after:

        if a not in graph:
            graph[a] = []

        graph[a].append(b)

    visited = {broken}
    stack = [broken]

    while stack:

        job = stack.pop()

        for child in graph.get(job, []):

            if child not in visited:

                visited.add(child)
                stack.append(child)
    visited.remove(broken)

    return sorted(visited)
    


ROUTES = [("VNO", "RIX"), ("RIX", "HEL"), ("VNO", "WAW"), ("WAW", "HEL"), ("HEL", "OSL")]
RULES = [("bronze", "silver"), ("silver", "gold"), ("silver", "report")]


def _big_grid():
    return count_blocked_zones(["#" * 300] * 300) == 1


def _run():
    tests = [
        ("count_blocked_zones example", lambda: count_blocked_zones(["##..", "#...", "..##"]), 2),
        ("count_blocked_zones diagonal is not touching", lambda: count_blocked_zones(["#.", ".#"]), 2),
        ("count_blocked_zones nothing blocked", lambda: count_blocked_zones(["...", "..."]), 0),
        ("count_blocked_zones empty grid", lambda: count_blocked_zones([]), 0),
        ("count_blocked_zones 300x300 all blocked (no recursion limit)", _big_grid, True),
        ("fewest_flights example", lambda: fewest_flights(ROUTES, "VNO", "OSL"), 3),
        ("fewest_flights both directions", lambda: fewest_flights(ROUTES, "OSL", "WAW"), 2),
        ("fewest_flights same airport", lambda: fewest_flights(ROUTES, "RIX", "RIX"), 0),
        ("fewest_flights impossible", lambda: fewest_flights(ROUTES + [("LIS", "OPO")], "VNO", "LIS"), -1),
        ("job_order example", lambda: job_order(["silver", "bronze", "gold", "report"], RULES),
         ["bronze", "silver", "gold", "report"]),
        ("job_order independent jobs alphabetically", lambda: job_order(["c", "a", "b"], []), ["a", "b", "c"]),
        ("job_order cycle", lambda: job_order(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")]), None),
        ("job_order ready job waits for ALL its inputs",
         lambda: job_order(["ref", "bronze", "silver", "gold"], [("bronze", "silver"), ("silver", "gold"), ("ref", "gold")]),
         ["bronze", "ref", "silver", "gold"]),
        ("affected_downstream example",
         lambda: affected_downstream(RULES + [("ref", "gold")], "silver"), ["gold", "report"]),
        ("affected_downstream leaf", lambda: affected_downstream(RULES, "gold"), []),
        ("affected_downstream survives a cycle",
         lambda: affected_downstream([("a", "b"), ("b", "c"), ("c", "a")], "a"), ["b", "c"]),
    ]
    passed = 0
    for name, fn, expected in tests:
        try:
            got = fn()
        except Exception as e:  # show the error instead of crashing
            got = f"error: {e!r}"[:120]
        ok = got == expected
        passed += ok
        print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"   expected {expected!r}, got {got!r}"))
    print(f"\nRESULT: {passed}/{len(tests)} PASS")


if __name__ == "__main__":
    _run()
