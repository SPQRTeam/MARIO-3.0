#!/usr/bin/env python3
import runpy
import sys

if len(sys.argv) < 2:
    sys.exit(f"Usage: {sys.argv[0]} <module> [args...]")

# handle me forgetting modules are dot-separated w/o .py, not file paths
module = (
    sys.argv[1]
    .removesuffix(".py")
    .lstrip("./\\")
    .replace("/", ".")
    .replace("\\", ".")
)

sys.argv = sys.argv[1:]  # Drop the runner script so the module gets its own args

if "" not in sys.path:
    sys.path.insert(0, "")  # Match `python -m` behavior for local modules

runpy.run_module(module, run_name="__main__", alter_sys=True)
