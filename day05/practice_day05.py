"""Day 5 coding practice. Closed book, no AI help, no LeetCode tab, 25 minutes.
Patterns: binary search and heaps. Do NOT import bisect: write the search yourself (interviewers ask).
Write your code inside the functions, then run:  python day05/practice_day05.py
"""
import heapq  # allowed: heaps are a tool you are expected to use
import random
import time


def pair_to_target(weights, target):
    """REPAIR (5 min). Your Day 4 version passed all 4 tests, but it has a hidden bug.
    Same rules as Day 4: return (i, j), i < j, weights[i] + weights[j] == target; the pair with the
    smallest j, and for that j the smallest i; None if there is no pair. Two new tests below catch it."""
    # your code here (delete the raise line)
    result={}

    for i in range(len(weights)):
        required=target-weights[i]

        if required in result:
            return (result[required],i)
        if weights[i] not in result:
            result[weights[i]]=i
    return None


def first_at_or_after(times, t):
    """times: scan minutes, sorted ascending (may repeat). Return the index of the FIRST time >= t,
    or len(times) if there is none.  Example: [3, 5, 5, 9], 5 -> 1;  [3, 5, 5, 9], 10 -> 4
    Must be O(log n): binary search (LeetCode 35, Search Insert Position)."""
    # your code here (delete the raise line)
    low=0
    high=len(times)

    while low<high:
        mid=(low+high)//2

        if times[mid]<t:
            low=mid+1
        else:
            high=mid
    return low


def k_heaviest(weights, k):
    """The k heaviest bag weights, heaviest first. Example: [7, 2, 9, 4, 9], 2 -> [9, 9]
    Use a min-heap of size k: O(n log k), not a full sort (LeetCode 215 / 703)."""
    # your code here (delete the raise line)
    heap=[]

    for num in weights:
        heapq.heappush(heap,num)

        if len(heap) > k:
            heapq.heappop(heap)
    return sorted(heap, reverse=True)


def merge_feeds(feeds):
    """feeds: several lists of (minute, bag_id), each already sorted by minute (one list per belt).
    Return ONE list of all events sorted by minute (ties: smaller bag_id first).
    Example: [[(1, "A"), (4, "B")], [(2, "C")], []] -> [(1, "A"), (2, "C"), (4, "B")]
    Use a heap holding the next event of each feed (LeetCode 23, Merge k Sorted Lists)."""
    # your code here (delete the raise line)
    heap=[]

    for i in range (len(feeds)):
        if len(feeds[i])>0:
            heapq.heappush(heap,(feeds[i][0],i,0))
    result=[]

    while heap:
        value,feed_index, position=heapq.heappop(heap)

        result.append(value)

        next_pos=position+1

        if next_pos <len(feeds[feed_index]):
            next_val=feeds[feed_index][next_pos]

            heapq.heappush(heap,(next_val,feed_index,next_pos))
    return result


def min_trolley_capacity(bags, trips):
    """Bonus. Bags must leave IN ORDER; each trolley trip carries consecutive bags up to a capacity (kg).
    Return the smallest capacity that moves every bag in at most `trips` trips.
    Example: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 5 -> 15
    Pattern: binary search on the ANSWER (LeetCode 1011). Range: max(bags) .. sum(bags)."""
    # your code here (delete the raise line)

    def fits(capacity):
        used_trips=1
        current_load=0

        for bag in bags:
            if current_load+bag<=capacity:
                current_load=current_load+bag
            else:
                current_load=bag
                used_trips=used_trips+1
        return used_trips<=trips

    low=max(bags)
    high=sum(bags)

    while low<high:
        mid=(low+high)//2

        if fits(mid):
            high=mid
        else:
            low=mid+1
    return low


def _timing_search():
    times = sorted(random.Random(7).randrange(0, 10_000_000) for _ in range(200_000))
    queries = random.Random(8).sample(range(10_000_000), 20_000)
    start = time.perf_counter()
    for q in queries:
        i = first_at_or_after(times, q)
        if not (i == len(times) or times[i] >= q) or (i > 0 and times[i - 1] >= q):
            return False
    return time.perf_counter() - start < 1.0  # a linear scan needs about 2 billion steps here


def _run():
    tests = [
        ("pair_to_target Day 4 example", lambda: pair_to_target([8, 3, 11, 5, 4], 9), (3, 4)),
        ("pair_to_target repeated weight is not a pair", lambda: pair_to_target([4, 4, 6], 10), (0, 2)),
        ("pair_to_target no pair, repeated weight", lambda: pair_to_target([3, 3], 10), None),
        ("first_at_or_after example", lambda: first_at_or_after([3, 5, 5, 9], 5), 1),
        ("first_at_or_after past the end", lambda: first_at_or_after([3, 5, 5, 9], 10), 4),
        ("first_at_or_after before the start", lambda: first_at_or_after([3, 5, 5, 9], 0), 0),
        ("first_at_or_after empty", lambda: first_at_or_after([], 4), 0),
        ("first_at_or_after is O(log n) (timing)", _timing_search, True),
        ("k_heaviest example", lambda: k_heaviest([7, 2, 9, 4, 9], 2), [9, 9]),
        ("k_heaviest k = all", lambda: k_heaviest([3, 1, 2], 3), [3, 2, 1]),
        ("k_heaviest k = 0", lambda: k_heaviest([3, 1, 2], 0), []),
        ("merge_feeds example", lambda: merge_feeds([[(1, "A"), (4, "B")], [(2, "C")], []]), [(1, "A"), (2, "C"), (4, "B")]),
        ("merge_feeds ties by bag_id", lambda: merge_feeds([[(5, "Z")], [(5, "A"), (6, "B")]]), [(5, "A"), (5, "Z"), (6, "B")]),
        ("merge_feeds nothing", lambda: merge_feeds([[], []]), []),
        ("min_trolley_capacity example", lambda: min_trolley_capacity([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 5), 15),
        ("min_trolley_capacity uneven", lambda: min_trolley_capacity([3, 2, 2, 4, 1, 4], 3), 6),
        ("min_trolley_capacity one trip each", lambda: min_trolley_capacity([1, 2, 3, 1, 1], 4), 3),
    ]
    passed = 0
    for name, fn, expected in tests:
        try:
            got = fn()
        except Exception as e:  # show the error instead of crashing
            got = f"error: {e!r}"
        ok = got == expected
        passed += ok
        print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"   expected {expected!r}, got {got!r}"))
    print(f"\nRESULT: {passed}/{len(tests)} PASS")


if __name__ == "__main__":
    _run()
