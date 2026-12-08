"""Compiler-accelerated execution benchmark: models x backends x modes x precisions x batch sizes.

A thin wrapper around ``python -m axyvora.accel bench`` that runs from a source checkout::

    python benchmarks/bench.py --model mlp,cnn,transformer --backends eager,compile,onnxruntime,torch-compile \\
        --batch 1,8,32,128 --out results/accel
    python benchmarks/bench.py --model resnet --backends eager,inductor,onnxrt --batch 1,32   # aliases work
    python benchmarks/bench.py --quick                                                         # smoke run

``python benchmarks/bench.py -h`` lists every option; docs/accel.md explains the methodology and
how to read the results.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from axyvora.accel.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["bench"] + sys.argv[1:]))
