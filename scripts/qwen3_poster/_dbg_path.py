import sys, os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, os.pardir, os.pardir))
print("PYTHONPATH env:", os.environ.get("PYTHONPATH"))
print("BEFORE path[:4]:", sys.path[:4])
for _p in (_PROJECT_ROOT, _SCRIPT_DIR):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)
print("AFTER  path[:4]:", sys.path[:4])
import explore_training
print("resolved ->", explore_training.__file__)
print("has PROMPT_TEMPLATE:", hasattr(explore_training, "PROMPT_TEMPLATE"))
