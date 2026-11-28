def find_step(steps, target):
    """steps: distinct checkpoint steps of a ring buffer, sorted and then rotated
    (e.g. [700, 800, 100, 200]). Index of target or -1, in O(log n)."""
    lo, hi = 0, len(steps) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if steps[mid] == target:
            return mid
        if steps[lo] <= steps[mid]:  # the left half is sorted
            if steps[lo] <= target < steps[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        elif steps[mid] < target <= steps[hi]:  # else the right half is
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
