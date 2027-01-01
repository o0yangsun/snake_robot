"""Run in PyCharm to watch the 40-joint ground gait. Close the viewer to stop."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

from cpedal40 import main

if __name__ == "__main__":
    main(["--view", "--mode", "tuned", "--cycles", "10"])
