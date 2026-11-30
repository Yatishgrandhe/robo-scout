"""Weighted on/other/off/lost summary of an eval_tracking log: python scripts/sweep_summary.py <log>"""
import re
import sys

on = other = off = lost = n = 0
for line in open(sys.argv[1]):
    m = re.search(r"on\s+(\d+)%\s+other\s+(\d+)%\s+off\s+(\d+)%\s+lost\s+(\d+)%\s+n (\d+)", line)
    if m:
        a, b, c, d, k = map(int, m.groups())
        on += a * k; other += b * k; off += c * k; lost += d * k; n += k
print(f"on {on / n:.1f}%  other {other / n:.1f}%  off {off / n:.1f}%  lost {lost / n:.1f}%  n {n}")
