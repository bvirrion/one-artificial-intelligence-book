"""Book 20 -- en. An interview book: it defines nothing and carries no term links (sources/INTERVIEW_BOOKS.md).

This file exists only so that tools/gates.sh book interviews-1 can run the linker's --check, which must find nothing.
"""
AMBIG_POLICY = "drop"
STOP = set()
DROP = set()
NO_CAPITAL = set()
EXTRA = {}
EXTRA_PROTECT = []
