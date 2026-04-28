"""
gunicorn_config.py
------------------
The on_starting hook runs ONCE before any worker is forked.
This trains all models synchronously so workers inherit a populated MODELS dict.
"""

import app as flask_app

bind    = "0.0.0.0:8000"
workers = 1
timeout = 600          # 10-min timeout covers training time
preload_app = True     # load app code before forking — workers share MODELS in memory

def on_starting(server):
    print("[gunicorn] on_starting: training all models now...", flush=True)
    flask_app.train_all()
    print("[gunicorn] on_starting: models ready — starting workers.", flush=True)
