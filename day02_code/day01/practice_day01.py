"""
Day 1 coding practice. Closed book, no AI help, 25 minutes.

Write your code inside the three functions, then run:
    python day01/practice_day01.py

Every test prints PASS or FAIL.
Paste the final line into your report.
"""


def latest_status(events):
    """
    events: list of (bag_id, timestamp, status) in ANY order.

    Return a dict {bag_id: status} keeping only the status
    with the highest timestamp per bag.

    Example:
        [("B1", 5, "LOADED"), ("B1", 2, "CHECKED_IN")]
        -> {"B1": "LOADED"}

    Aim: one pass, O(n).
    """
    latest = {}

    for bag_id, timestamp, status in events:
        if bag_id not in latest or timestamp > latest[bag_id][0]:
            latest[bag_id] = (timestamp, status)

    return {
        bag_id: value[1]
        for bag_id, value in latest.items()
    }


def busiest_window(timestamps, window):
    """
    timestamps: event times in seconds (unsorted, may repeat).
    window: length in seconds.

    Return the largest number of events inside any interval
    [start, start + window).

    Example:
        [1, 2, 3, 10], window 5 -> 3

    Aim: sort once, then two pointers: O(n log n).
    """
    if not timestamps:
        return 0

    ts_ordered = sorted(timestamps)
    max_count = 0

    for i in range(len(ts_ordered)):
        count = 0

        for j in range(i, len(ts_ordered)):
            if ts_ordered[j] - ts_ordered[i] < window:
                count += 1
            else:
                break

        if count > max_count:
            max_count = count

    return max_count


def first_repeated_tag(tags):
    """
    Bonus.

    Return the first tag that appears a second time
    while reading left to right, or None.

    Example:
        ["A", "B", "C", "B", "A"] -> "B"
    """
    seen = set()

    for tag in tags:
        if tag in seen:
            return tag

        seen.add(tag)

    return None


def _run():
    tests = [
        (
            "latest_status basic",
            lambda: latest_status([
                ("B1", 5, "LOADED"),
                ("B1", 2, "CHECKED_IN")
            ]),
            {"B1": "LOADED"}
        ),
        (
            "latest_status many bags",
            lambda: latest_status([
                ("B2", 1, "IN"),
                ("B1", 3, "SORTED"),
                ("B2", 9, "ON_BELT"),
                ("B1", 7, "LOADED"),
                ("B3", 4, "IN")
            ]),
            {
                "B1": "LOADED",
                "B2": "ON_BELT",
                "B3": "IN"
            }
        ),
        (
            "latest_status empty",
            lambda: latest_status([]),
            {}
        ),
        (
            "busiest_window example",
            lambda: busiest_window([1, 2, 3, 10], 5),
            3
        ),
        (
            "busiest_window unsorted + repeats",
            lambda: busiest_window([30, 5, 5, 6, 31, 33, 34], 5),
            4
        ),
        (
            "busiest_window edge is open",
            lambda: busiest_window([0, 5, 10], 5),
            1
        ),
        (
            "busiest_window empty",
            lambda: busiest_window([], 60),
            0
        ),
        (
            "first_repeated_tag",
            lambda: first_repeated_tag(["A", "B", "C", "B", "A"]),
            "B"
        ),
        (
            "first_repeated_tag none",
            lambda: first_repeated_tag(["A", "B"]),
            None
        ),
    ]

    passed = 0

    for name, fn, expected in tests:
        try:
            got = fn()
        except Exception as e:
            got = f"error: {e!r}"

        ok = got == expected
        passed += ok

        print(
            ("PASS " if ok else "FAIL ")
            + name
            + (
                ""
                if ok
                else f"   expected {expected!r}, got {got!r}"
            )
        )

    print(f"\nRESULT: {passed}/{len(tests)} PASS")


if __name__ == "__main__":
    _run()