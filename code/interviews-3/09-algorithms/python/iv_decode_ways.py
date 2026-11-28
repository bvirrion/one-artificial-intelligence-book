def decode_ways(s):
    """Ways to read a digit string as token ids from 1 to 26, each id written
    without leading zeros. O(n) time, O(1) memory."""
    prev, cur = 1, 1 if s and s[0] != "0" else 0  # ways for s[:i-1], s[:i]
    for i in range(1, len(s)):
        one = cur if s[i] != "0" else 0
        two = prev if s[i - 1] == "1" or (s[i - 1] == "2" and s[i] <= "6") else 0
        prev, cur = cur, one + two
    return cur if s else 0
