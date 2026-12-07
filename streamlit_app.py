import os
import runpy
import sys

APP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "floccare-bandaid")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

runpy.run_path(os.path.join(APP_DIR, "app.py"), run_name="__main__")
