import sys

print(f"Python: {sys.version.split()[0]}")

try:
    import torch
    print(f"torch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
except Exception as e:
    print(f"torch import FAILED: {e}")

try:
    import faster_whisper  # noqa: F401
    print("faster_whisper: OK")
except Exception as e:
    print(f"faster_whisper import FAILED: {e}")

try:
    import tkinterdnd2  # noqa: F401
    print("tkinterdnd2: OK")
except Exception as e:
    print(f"tkinterdnd2 import FAILED: {e}")
