"""Start the STT server: a local Ray instance, Ray Serve's HTTP proxy, and the app in app.py. Runs until SIGTERM/SIGINT.

    serving/.venv/bin/python serving/serve.py      (normally through serving/ctl.sh start)
"""
import os
import signal
import sys
import threading
from pathlib import Path

import ray
from ray import serve

HERE = Path(__file__).resolve().parent
PASS = ("HIMA_", "INGRESS_", "STT_")
env = {k: v for k, v in os.environ.items() if k.startswith(PASS)}
env.update(PYTHONPATH=str(HERE), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")

ray.init(num_gpus=1, num_cpus=int(os.environ.get("RAY_CPUS", "8")), object_store_memory=1 << 30, include_dashboard=False,
         runtime_env={"env_vars": env}, logging_level="WARNING")
serve.start(http_options={"host": os.environ.get("STT_HOST", "127.0.0.1"), "port": int(os.environ.get("STT_PORT", "8040")),
                          "request_timeout_s": 30}, logging_config={"enable_access_log": False, "log_level": "WARNING"})
sys.path.insert(0, str(HERE))
from app import build  # noqa: E402

serve.run(build(), name="stt", route_prefix="/")
print("STT server up", flush=True)
stop = threading.Event()
for s in (signal.SIGTERM, signal.SIGINT):
    signal.signal(s, lambda *_: stop.set())
stop.wait()
print("stopping", flush=True)
serve.shutdown()
ray.shutdown()
