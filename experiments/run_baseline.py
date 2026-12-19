"""Compatibility entry point for the current benchmark suite.

The uploaded archive's former run_baseline.py began midway through a function
and could not be executed. Its original fragment is preserved in
run_baseline_truncated_legacy.py.txt.
"""
from run_benchmarks import main

if __name__ == "__main__":
    main()
