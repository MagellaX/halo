"""Narrow offline intervention. Restore zeros immediately after an identifiable row centering operation."""

from __future__ import annotations

import ast
import re

from .gap_panel import _sha

CENTER = re.compile(r"^(    \w+ = )(?P<term>(?P<x>z|value) - "
                    r"(?:tl.sum\((?P=x), 0\) / COLS|mean_z|mean|center))$", re.MULTILINE)


def repair(src):
    if ("valid = col < COLS" not in src or "tl.rsqrt(" not in src or len(CENTER.findall(src)) != 1
            or "tl.sum(" not in src):
        return None
    match = CENTER.search(src)
    term, x = match["term"], match["x"]
    right = term.split(" - ")[1]
    if not right.startswith("tl.sum") and f"    {right} = tl.sum({x}, 0) / COLS\n" not in src[:match.start()]:
        return None
    edited = src[:match.start()] + match[1] + f"tl.where(valid, {term}, 0.0)" + src[match.end():]
    try:
        ast.parse(edited)
    except SyntaxError:
        return None
    return edited


def softmax(src):
    """Prevent padded zero logits from contributing probability mass."""
    pattern = r"^    z = x \+ [0-9.]+ \* residual$"
    if ("valid = col < COLS" not in src or "tl.max(z, 0)" not in src or "tl.exp(" not in src
            or "tl.where(" in src or "tl.sum(" not in src or len(re.findall(pattern, src, re.MULTILINE)) != 1):
        return None
    edited = re.sub(pattern, r"\g<0>\n    z = tl.where(valid, z, -1.0e30)", src, flags=re.MULTILINE)
    try:
        ast.parse(edited)
    except SyntaxError:
        return None
    return edited


def bank(draw, edit_fn=repair):
    """Keep originals next to edits to check for nondeterminism. Use no ground-truth label for selection."""
    result = {}
    for s in draw["siblings"]:
        edit = edit_fn(s["source"])
        if edit:
            result[s["digest"]] = s["source"]
            result[_sha(edit)] = edit
    return result
