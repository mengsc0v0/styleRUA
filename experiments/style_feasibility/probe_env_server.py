"""Drop-in replacement for RPent's ``robots/libero/env_server.py`` with the probe on.

Same command line; run with RPent's interpreter.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_root = os.environ.get("RPENT_ROOT")
if _root and _root not in sys.path:
    sys.path.insert(0, _root)

import style_probe  # noqa: E402

if __name__ == "__main__":
    style_probe.serve_main()
