"""Day 7 coding practice. Closed book, no AI help, no LeetCode tab, 25 minutes.
Pattern: weighted shortest paths. Dijkstra (a heap of (cost, node)) and, for the bonus, a limit on stops.
Yesterday's BFS finds the fewest FLIGHTS; today each flight has a PRICE, and the cheapest trip may
have more flights. BFS is wrong here: the first time you reach the goal is not the cheapest.
Write your code inside the functions, then run:  python day07/practice_day07.py
"""
import heapq  # allowed: the heap is the core of Dijkstra
import random
import time




def cheapest_route(flights, start, goal):
    """flights: list of (from, to, price_eur), ONE direction each, prices >= 0.
    Return the lowest total price from start to goal; 0 if start == goal; -1 if impossible.
    Example: [("VNO", "RIX", 40), ("RIX", "HEL", 30), ("VNO", "HEL", 90), ("HEL", "OSL", 50)], "VNO", "OSL" -> 120
    Pattern: Dijkstra with a min-heap (LeetCode 743 / 1514). Skip a node you already settled."""
    # your code here (delete the raise line)
    if start == goal:
        return 0
    graph={}

    for u,v,price in flights:
        graph.setdefault(u,[]).append((v,price))

    heap=[(0,start)]
    visited =set()

    while heap:
        cost, airport=heapq.heappop(heap)

        if airport in visited:
            continue
        visited.add(airport)

        if airport==goal:
            return cost
        for next_airport, price in graph.get(airport,[]):
            if next_airport not in visited:
                heapq.heappush(heap,(cost+price, next_airport))  
    return -1


def time_to_alert_all(links, n, source):
    """n ops desks numbered 1..n. links: (u, v, minutes) = an alert from desk u reaches desk v after `minutes`
    (one direction). Return the minutes until EVERY desk has the alert sent from `source`; -1 if a desk
    is never reached.  Example: [(2, 1, 1), (2, 3, 1), (3, 4, 1)], 4, 2 -> 2
    Pattern: LeetCode 743 (Network Delay Time): Dijkstra from source, answer = the largest shortest time."""
    # your code here (delete the raise line)
    graph={}

    for u,v, minutes in links:
        graph.setdefault(u,[]).append((v,minutes))

    heap=[(0,source)]
    distances={}

    while heap:
        time, desk=heapq.heappop(heap)

        if desk in distances:
            continue
        distances[desk]=time

        for next_desk, minutes in graph.get(desk,[]):
            if next_desk not in distances:
                heapq.heappush(heap, (time+minutes, next_desk))
    if len(distances)!=n:
        return -1
    return max(distances.values())


def cheapest_path(flights, start, goal):
    """Same input as cheapest_route. Return (price, [airports from start to goal]) for the cheapest trip,
    or (-1, []) if impossible; (0, [start]) if start == goal.
    Example (flights above): -> (120, ["VNO", "RIX", "HEL", "OSL"])
    Pattern: Dijkstra + a `came_from` dict, then walk back from goal (like lineage back to the source)."""
    # your code here (delete the raise line)
    if start ==goal:
        return (0,[start])
    graph={}

    for u,v,price in flights:
        graph.setdefault(u,[]).append((v,price))

    heap=[(0,start)]
    distances={start:0}
    parent={}

    while heap:
        cost, airport=heapq.heappop(heap)

        if cost >distances.get(airport,float("inf")):
            continue
        if airport==goal:
            path=[]
            current=goal

            while current!=start:
                path.append(current)
                current=parent[current]
            path.append(start)
            path.reverse()

            return(cost,path)
        for next_airport,price in graph.get(airport,[]):
            new_cost=cost+price
            if new_cost<distances.get(next_airport,float("inf")):
                distances[next_airport]=new_cost
                parent[next_airport]=airport

                heapq.heappush(heap,(new_cost,next_airport))
    
    return(-1,[])


def cheapest_within_stops(flights, start, goal, max_stops):
    """Bonus. Cheapest price from start to goal using at most `max_stops` stops in between
    (max_stops = 0 means a direct flight only). -1 if impossible.
    Example: [("VNO", "RIX", 40), ("RIX", "HEL", 30), ("VNO", "HEL", 90)], "VNO", "HEL", 0 -> 90
    Pattern: LeetCode 787. Plain Dijkstra on price is WRONG here (the cheapest path may use too many
    stops). Use Bellman-Ford for max_stops + 1 rounds, copying the prices each round."""
    # your code here (delete the raise line)
    if start==goal:
        return 0
    costs={start:0}
    
    for _ in range(max_stops+1):
        new_costs=costs.copy()

        for u,v,price in flights:
            if u in costs:
                total=costs[u]+price

                if total<new_costs.get(v,float("inf")):
                    new_costs[v]=total
        costs=new_costs

    return costs.get(goal,-1)


FLIGHTS = [("VNO", "RIX", 40), ("RIX", "HEL", 30), ("VNO", "HEL", 90), ("HEL", "OSL", 50)]


def _timing():
    rnd = random.Random(11)
    n = 20_000
    flights = [(i, i + 1, rnd.randint(1, 9)) for i in range(n - 1)]
    flights += [(rnd.randrange(n), rnd.randrange(n), rnd.randint(5, 60)) for _ in range(80_000)]
    t = time.perf_counter()
    got = cheapest_route(flights, 0, n - 1)
    # an O(V^2) "scan every node for the next cheapest" version needs about 400 million steps here
    return got > 0 and time.perf_counter() - t < 2.0


def _run():
    tests = [
        ("cheapest_route example", lambda: cheapest_route(FLIGHTS, "VNO", "OSL"), 120),
        ("cheapest_route more flights can be cheaper (BFS would say 90)",
         lambda: cheapest_route(FLIGHTS, "VNO", "HEL"), 70),
        ("cheapest_route one direction only", lambda: cheapest_route(FLIGHTS, "OSL", "VNO"), -1),
        ("cheapest_route same airport", lambda: cheapest_route(FLIGHTS, "RIX", "RIX"), 0),
        ("cheapest_route unknown airport", lambda: cheapest_route(FLIGHTS, "VNO", "LIS"), -1),
        ("cheapest_route zero-price leg", lambda: cheapest_route([("A", "B", 0), ("B", "C", 5), ("A", "C", 6)], "A", "C"), 5),
        ("cheapest_route uses a heap (timing, 20k airports, 100k flights)", _timing, True),
        ("time_to_alert_all example", lambda: time_to_alert_all([(2, 1, 1), (2, 3, 1), (3, 4, 1)], 4, 2), 2),
        ("time_to_alert_all unreachable desk", lambda: time_to_alert_all([(1, 2, 1)], 3, 1), -1),
        ("time_to_alert_all slow direct link", lambda: time_to_alert_all([(1, 2, 9), (1, 3, 2), (3, 2, 3)], 3, 1), 5),
        ("time_to_alert_all single desk", lambda: time_to_alert_all([], 1, 1), 0),
        ("cheapest_path example", lambda: cheapest_path(FLIGHTS, "VNO", "OSL"), (120, ["VNO", "RIX", "HEL", "OSL"])),
        ("cheapest_path impossible", lambda: cheapest_path(FLIGHTS, "OSL", "VNO"), (-1, [])),
        ("cheapest_path same airport", lambda: cheapest_path(FLIGHTS, "HEL", "HEL"), (0, ["HEL"])),
        ("cheapest_within_stops direct only", lambda: cheapest_within_stops(FLIGHTS, "VNO", "HEL", 0), 90),
        ("cheapest_within_stops one stop", lambda: cheapest_within_stops(FLIGHTS, "VNO", "HEL", 1), 70),
        ("cheapest_within_stops limit bites", lambda: cheapest_within_stops(FLIGHTS, "VNO", "OSL", 1), 140),
        ("cheapest_within_stops impossible", lambda: cheapest_within_stops(FLIGHTS, "VNO", "OSL", 0), -1),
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
