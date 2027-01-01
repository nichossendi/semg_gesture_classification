# PyTorch must be imported before scikit-learn: with scikit-learn loaded first, CNN training
# segfaults in batch-norm on macOS/conda (scripts/diagnose_torch.py). OMP_NUM_THREADS=1 also avoids it.
try:
    import torch  # noqa: F401
except ImportError:
    pass

