"""ShardEval: measure multi-turn degradation of your own evals."""

from .core import Report, RuleSharder, Task, load_tasks, run_eval

__version__ = "0.15.3"
__all__ = ["Report", "RuleSharder", "Task", "load_tasks", "run_eval"]
