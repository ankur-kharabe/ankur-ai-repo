"""Day 2 coding practice. Closed book, no AI help, 25 minutes.
Write your code inside the four functions, then run:  python day02/practice_day02.py
Every test prints PASS or FAIL. Paste the final line into your report.
"""
import time


def dedupe_latest(rows):
    """Repair of Day 1, Q2. rows: list of dicts with keys "id" and "ts" (and maybe others).
    Keep only the row with the highest ts for each id. If two rows tie on ts, keep the LATER one in the list.
    Return the kept rows sorted by id.
    Example: [{"id": "A", "ts": 1}, {"id": "A", "ts": 5}, {"id": "B", "ts": 2}]
          -> [{"id": "A", "ts": 5}, {"id": "B", "ts": 2}]
    Aim: one pass with a dict, then one sort."""
    # your code here
    latest = {}    
    for r in rows:
        if r["id"] not in latest or r["ts"] >= latest[r["id"]]["ts"]:
            latest[r["id"]] = r
    rsult=sorted(latest.values(),key=lambda r:r["id"])
    return list(latest.values())


def busiest_window_fast(timestamps, window):
    """Same problem as Day 1, but now it must be O(n log n): sort once, then two pointers.
    Return the largest number of events inside any interval [start, start + window).
    Example: [1, 2, 3, 10], window 5 -> 3
    Your Day 1 version restarted the inner loop for every i. Here the left pointer only moves forward."""
    # your code here
    t = sorted(timestamps)    
    best = left = 0    
    for right in range(len(t)):        
        while t[right] - t[left] >= window:            
            left += 1        
        best = max(best, right - left + 1)    
    return best


def longest_calm_stretch(loads, limit):
    """loads: belt load per minute (whole numbers >= 0). limit: maximum total load allowed.
    Return the length of the longest run of CONSECUTIVE minutes whose total load is <= limit.
    Example: [3, 1, 2, 7, 1, 1], limit 6 -> 3   (3 + 1 + 2 = 6)
    Aim: sliding window, O(n)."""
    # your code here
    left=total=best=0
    for right in range(len(loads)):
        total+=loads[right]

        while total>limit:
            total-=loads[left]
            left+=1
        length=right-left+1

        if length > best:
            best=length
    return best


def balanced(text):
    """Bonus. True if every bracket ( [ { is closed by the matching ) ] } in the right order.
    Other characters are ignored.
    Example: "cfg{rules[(a)]}" -> True,  "([)]" -> False
    Aim: a stack (a Python list)."""
    # your code here
    rules=[]

    for ch in text:
        if ch == "(" or ch == "[" or ch== "{":
            rules.append(ch)
        elif ch == ")" or ch == "]" or ch== "}":
            if len(rules)==0:
                return False

            last=rules.pop()

            if ch == ")" and last != "(":
                return False
            elif ch == "]" and last != "[":
                return False
            elif ch == "}" and last != "{":
                return False
    if len(rules) ==0:
        return True
    else:
        return False


def _timing_test():
    data = [7] * 3000  # 3,000 events at the same second: an O(n^2) scan does about 4.5 million steps
    start = time.perf_counter()
    got = busiest_window_fast(data, 10)
    took = time.perf_counter() - start
    return got == 3000 and took < 0.1


def _run():
    tests = [
        ("dedupe_latest basic", lambda: dedupe_latest([{"id": "A", "ts": 1}, {"id": "A", "ts": 5}, {"id": "B", "ts": 2}]),
         [{"id": "A", "ts": 5}, {"id": "B", "ts": 2}]),
        ("dedupe_latest keeps other fields", lambda: dedupe_latest([{"id": "X", "ts": 9, "s": "new"}, {"id": "X", "ts": 3, "s": "old"}]),
         [{"id": "X", "ts": 9, "s": "new"}]),
        ("dedupe_latest tie keeps later", lambda: dedupe_latest([{"id": "A", "ts": 4, "v": 1}, {"id": "A", "ts": 4, "v": 2}]),
         [{"id": "A", "ts": 4, "v": 2}]),
        ("dedupe_latest empty", lambda: dedupe_latest([]), []),
        ("busiest_window_fast example", lambda: busiest_window_fast([1, 2, 3, 10], 5), 3),
        ("busiest_window_fast unsorted + repeats", lambda: busiest_window_fast([30, 5, 5, 6, 31, 33, 34], 5), 4),
        ("busiest_window_fast edge is open", lambda: busiest_window_fast([0, 5, 10], 5), 1),
        ("busiest_window_fast is O(n log n) (timing)", _timing_test, True),
        ("longest_calm_stretch example", lambda: longest_calm_stretch([3, 1, 2, 7, 1, 1], 6), 3),
        ("longest_calm_stretch one big minute", lambda: longest_calm_stretch([9, 9], 5), 0),
        ("longest_calm_stretch zeros count", lambda: longest_calm_stretch([0, 0, 4, 0], 4), 4),
        ("balanced true", lambda: balanced("cfg{rules[(a)]}"), True),
        ("balanced wrong order", lambda: balanced("([)]"), False),
        ("balanced unclosed", lambda: balanced("(("), False),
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
