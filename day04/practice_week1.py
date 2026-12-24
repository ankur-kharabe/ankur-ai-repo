"""Weekly test 1, Part C: coding. Closed book, no AI help, no LeetCode tab, 25 minutes.
Write your code inside the four functions, then run:  python day04/practice_week1.py
Every test prints PASS or FAIL; the last line gives your marks out of 10. Paste it into your report.
"""
import time
import heapq

def pair_to_target(weights, target):
    """Bag weights in kg, in belt order. Return (i, j), i < j, two positions whose weights add up to
    `target`, or None. If several pairs exist: the pair whose SECOND position j is smallest, and for
    that j the smallest i.  Example: [8, 3, 11, 5, 4], 9 -> (3, 4)   (5 + 4)
    Pattern: hash map, one pass (LeetCode 1, Two Sum)."""
    # your code here (delete the raise line)
    pair={}
    for j in range(len(weights)):
        current=weights[j]
        needed=target-current
        if needed in pair:
            return (pair[needed],j)

        if needed not in pair:
                pair[needed]=j
        pair[current]=j
    return None


def longest_unique_run(tags):
    """Length of the longest run of CONSECUTIVE scans with no tag repeated.
    Example: ["A", "B", "C", "A", "D"] -> 4   (B, C, A, D)
    Must be O(n): sliding window (LeetCode 3)."""
    # your code here (delete the raise line)
    seen = set()
    left=longest=0

    for right in range(len(tags)):
        while tags[right] in seen:
            seen.remove(tags[left])
            left=left+1
        seen.add(tags[right])

        current_length=right-left+1

        if current_length > longest:
            longest=current_length
    return longest


def min_belts(unloads):
    """unloads: list of [start, end) minutes, one aircraft unload each, any order. An unload needs a
    belt for its whole time; a belt freed at minute 10 can take an unload starting at minute 10.
    Return the smallest number of belts needed.  Example: [[0, 30], [5, 10], [15, 20]] -> 2
    Pattern: sort by start + a min-heap of end times (LeetCode 253, Meeting Rooms II)."""
    # your code here (delete the raise line)
    unloads.sort()
    belts=[]
    
    for start, end in unloads:
        if belts and belts[0]<=start:
            heapq.heappop(belts)
        heapq.heappush(belts,end)
    return len(belts)


def minutes_until_heavier(loads):
    """Bonus. For each minute, how many minutes until a STRICTLY heavier belt load; 0 if never.
    Example: [3, 1, 4, 4, 2, 5] -> [2, 1, 3, 2, 1, 0]
    Pattern: monotonic stack, O(n) (LeetCode 739, Daily Temperatures)."""
    # your code here (delete the raise line)
    result=[0]* len(loads)
    stack=[]

    for i in range(len(loads)):
        while stack and loads[i] > loads[stack[-1]]:
            previous=stack.pop()
            result[previous]=i-previous 
        stack.append(i)

    return result


def _timing_unique():
    data = list(range(20000))  # all different: a restart-from-every-start scan does ~200 million steps
    start = time.perf_counter()
    got = longest_unique_run(data)
    return got == 20000 and time.perf_counter() - start < 0.5


def _run():
    tests = [
        ("pair_to_target example", lambda: pair_to_target([8, 3, 11, 5, 4], 9), (3, 4)),
        ("pair_to_target smallest j wins", lambda: pair_to_target([2, 7, 1, 8, 7], 9), (0, 1)),
        ("pair_to_target same weight twice", lambda: pair_to_target([5, 1, 5], 10), (0, 2)),
        ("pair_to_target none", lambda: pair_to_target([1, 2, 3], 100), None),
        ("longest_unique_run example", lambda: longest_unique_run(["A", "B", "C", "A", "D"]), 4),
        ("longest_unique_run repeat inside", lambda: longest_unique_run(list("abba")), 2),
        ("longest_unique_run empty", lambda: longest_unique_run([]), 0),
        ("longest_unique_run is O(n) (timing)", _timing_unique, True),
        ("min_belts example", lambda: min_belts([[0, 30], [5, 10], [15, 20]]), 2),
        ("min_belts touching reuse a belt", lambda: min_belts([[10, 20], [0, 10], [20, 30]]), 1),
        ("min_belts all overlap", lambda: min_belts([[1, 5], [2, 6], [3, 7], [4, 8]]), 4),
        ("min_belts empty", lambda: min_belts([]), 0),
        ("minutes_until_heavier example", lambda: minutes_until_heavier([3, 1, 4, 4, 2, 5]), [2, 1, 3, 2, 1, 0]),
        ("minutes_until_heavier falling", lambda: minutes_until_heavier([9, 7, 5]), [0, 0, 0]),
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
    print(f"\nRESULT: {passed}/{len(tests)} PASS   PART C MARKS: {round(passed / len(tests) * 10)}/10")


if __name__ == "__main__":
    _run()
