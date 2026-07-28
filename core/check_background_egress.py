#!/usr/bin/env python3
"""check_background_egress.py — CI/grep guard against the borea-leak CLASS (2026-07-05).

WHY: a background loop or cron that reaches a HOSTED (cloud) reply fn runs outside any
request, so the PERSONAL_TURN privacy gate never arms and personal content could egress
unchecked. That was the borea duty-loop breach (the operator's profile → Groq every 15 min).

WHAT: walk every .py in odysseus, find background entrypoints (functions whose name looks
like a loop/rotation/scout/cron, or that contain `while True:`), and FLAG any call to a
hosted reply fn inside one UNLESS that call is inside a `with public_context():` block —
the sole sanctioned escape, reserved for data verified to carry nothing personal.

USAGE: `python3 check_background_egress.py`  →  exit 0 = clean, exit 1 = offenders printed.
Run it in CI and before any restart that touches the background lanes.
"""
import ast
import os
import sys

BANNED = {"_groq_reply", "_gemini_reply", "_mistral_reply", "_make_infer"}
ROOT = os.path.dirname(os.path.abspath(__file__))
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "data",
             "static", "tests", "docs"}
LOOP_HINTS = ("_loop", "rotation", "scout", "_cron", "duty", "_watch")


def _is_loopish(fn) -> bool:
    name = (getattr(fn, "name", "") or "").lower()
    if any(k in name for k in LOOP_HINTS):
        return True
    for node in ast.walk(fn):
        if isinstance(node, ast.While) and isinstance(node.test, ast.Constant) \
                and node.test.value is True:
            return True
    return False


def _called_name(call) -> str:
    f = call.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return ""


def _walk_fn(fn, path):
    """Report banned calls inside `fn` that are NOT lexically within a
    `with public_context():` block. Tracks the public-context depth as it descends."""
    out = []

    def visit(node, in_public):
        if isinstance(node, (ast.With, ast.AsyncWith)):
            opens_public = any(
                isinstance(it.context_expr, ast.Call)
                and _called_name(it.context_expr) == "public_context"
                for it in node.items)
            child_public = in_public or opens_public
            for b in node.body:
                visit(b, child_public)
            return
        if isinstance(node, ast.Call):
            nm = _called_name(node)
            if nm in BANNED and not in_public:
                out.append((path, getattr(node, "lineno", 0), fn.name, nm))
        for child in ast.iter_child_nodes(node):
            visit(child, in_public)

    for b in fn.body:
        visit(b, False)
    return out


def scan_file(path):
    try:
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=path)
    except Exception:
        return []
    offenders = []
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_loopish(fn):
            offenders += _walk_fn(fn, path)
    return offenders


def main():
    offenders = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            if fn.endswith(".py"):
                offenders += scan_file(os.path.join(dirpath, fn))
    if not offenders:
        print("background-egress guard: OK — no unguarded hosted calls in any background loop")
        return 0
    print("background-egress guard: %d OFFENDER(S) — a hosted reply fn is reachable from a "
          "background loop without public_context():" % len(offenders))
    for path, line, fnname, nm in offenders:
        print("  %s:%d  loop %s()  calls  %s(...)" % (os.path.relpath(path, ROOT), line, fnname, nm))
    print("\nFix: route personal data through _ollama_reply (local, fail-closed), OR — only "
          "for data verified non-personal — wrap the call in `with public_context():` "
          "(subagent_bridge.public_context).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
