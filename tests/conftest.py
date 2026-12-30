import os

# ONNX Runtime's official builds send usage events to Microsoft unless this is set before the first import
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
