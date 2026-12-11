"""Insert a blank line before a Markdown list that directly follows a paragraph line (pandoc needs it).
Usage: python3 scripts/md_list_fix.py FILE.md"""
import re
import sys

p = sys.argv[1]
lines = open(p).read().split("\n")
out = []
item = re.compile(r"^(\s*)([-*]|\d+\.)\s")
for i, line in enumerate(lines):
    if item.match(line) and not line.startswith(" ") and out and out[-1].strip() and not item.match(out[-1]) \
            and not out[-1].startswith("  ") and not out[-1].startswith("|"):
        out.append("")
    out.append(line)
open(p, "w").write("\n".join(out))
