"""SQL validation and read-only execution.

Validation decides whether a statement is safe to run. Execution opens a
read-only connection and does not trust the caller to have validated it.
"""
