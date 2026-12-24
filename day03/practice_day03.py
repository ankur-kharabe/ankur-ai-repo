"""Day 3 coding practice. Closed book, no AI help, 25 minutes.
Write your code inside the four functions, then run:  python day03/practice_day03.py
Every test prints PASS or FAIL. Paste the final RESULT line into your report.
"""


def top_routes(incidents, k):
    """incidents: list of dicts, each with a "route" key like "VNO-RIX".
    Return the k routes with the most incidents as a list of (route, count) tuples,
    most incidents first; if two routes tie, the alphabetically smaller route first.
    Example: routes VNO-RIX, FRA-LIS, VNO-RIX, k=1 -> [("VNO-RIX", 2)]
    Pattern: hash map (count), then sort with a key. Spark: groupBy().count().orderBy()."""
    # your code here
    counts={}
    for incident in incidents:
        route=incident["route"]

        if route not in counts:
            counts[route]=1
        else :
            counts[route]=counts[route]+1
    result=sorted(counts.items(), key=lambda x: (-x[1],x[0])) 
    return result[:k]


def chunked(items, size):
    """Yield lists of `size` items from any iterable (the last chunk may be shorter).
    It must be LAZY: read only as many items as the chunk needs, because `items` may be a
    huge file or an endless stream. Example: list(chunked(range(5), 2)) -> [[0, 1], [2, 3], [4]]
    Pattern: generator (yield). Spark: like reading a stream in micro-batches."""
    # your code here
    chunk=[]

    for item in items:
        chunk.append(item)

        if len(chunk)== size:
            yield chunk
            chunk=[]
    if chunk:
        yield chunk


def merge_outages(outages):
    """outages: list of [start, end] minute pairs for belt outages, in any order (start <= end).
    Merge pairs that overlap or touch ([1, 3] and [3, 5] become [1, 5]). Return the merged
    list sorted by start. Example: [[8, 10], [1, 3], [2, 6]] -> [[1, 6], [8, 10]]
    Pattern: intervals (sort by start, then one pass)."""
    # your code here
    outages=sorted(outages)

    result=[]

    for outage in outages:
        start=outage[0]
        end=outage[1]

        if not result or start>result[-1][1]:
            result.append([start,end])
        else:
            result[-1][1]=max(result[-1][1],end)
    return result


def first_unique_tag(tags):
    """Bonus. Return the first tag in the list that appears exactly once, or None.
    Example: ["T1", "T2", "T1", "T3"] -> "T2"
    Pattern: count first, then one ordered pass."""
    # your code here
    counts={}

    for tag in tags:
        counts[tag]=counts.get(tag,0)+1
    for tag in tags:
        if counts[tag] == 1:
            return tag
    return None


def _stream_that_stops(n):
    """Yields 0..n-1, then complains: a lazy chunked() never gets that far for the first chunk."""
    yield from range(n)
    raise RuntimeError("read past the first chunk: not lazy")


def _run():
    r = [{"route": x} for x in ["VNO-RIX", "FRA-LIS", "VNO-RIX", "AMS-DUB", "FRA-LIS", "VNO-RIX"]]
    tests = [
        ("top_routes example", lambda: top_routes(r, 1), [("VNO-RIX", 3)]),
        ("top_routes tie is alphabetical", lambda: top_routes([{"route": "B"}, {"route": "A"}], 2), [("A", 1), ("B", 1)]),
        ("top_routes k bigger than routes", lambda: top_routes(r, 10), [("VNO-RIX", 3), ("FRA-LIS", 2), ("AMS-DUB", 1)]),
        ("chunked example", lambda: list(chunked(range(5), 2)), [[0, 1], [2, 3], [4]]),
        ("chunked exact fit", lambda: list(chunked("abcd", 2)), [["a", "b"], ["c", "d"]]),
        ("chunked empty", lambda: list(chunked([], 3)), []),
        ("chunked is lazy", lambda: next(iter(chunked(_stream_that_stops(10), 3))), [0, 1, 2]),
        ("merge_outages example", lambda: merge_outages([[8, 10], [1, 3], [2, 6]]), [[1, 6], [8, 10]]),
        ("merge_outages touching", lambda: merge_outages([[3, 5], [1, 3]]), [[1, 5]]),
        ("merge_outages inside another", lambda: merge_outages([[1, 10], [2, 3], [12, 12]]), [[1, 10], [12, 12]]),
        ("merge_outages empty", lambda: merge_outages([]), []),
        ("first_unique_tag example", lambda: first_unique_tag(["T1", "T2", "T1", "T3"]), "T2"),
        ("first_unique_tag none", lambda: first_unique_tag(["T1", "T1"]), None),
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
