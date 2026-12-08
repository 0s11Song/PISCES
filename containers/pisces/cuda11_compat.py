"""Apply the two CUDA 11.3 shared-storage compatibility edits in the image."""
from pathlib import Path
import sys

root = Path(sys.argv[1] if len(sys.argv) > 1 else "/opt/warp_gffa")
path = root / "src/gaffa/ffa_cuda_kernels.cuh"
source = path.read_text()
for name in ("shared_op", "op"):
    declaration = f"  __shared__ FfaCudaMergeOp {name};"
    if source.count(declaration) != 1:
        raise RuntimeError(f"Expected one shared declaration for {name}: {path}")
    storage = (
        f"  __shared__ __align__(alignof(FfaCudaMergeOp)) unsigned char {name}_storage[sizeof(FfaCudaMergeOp)];\n"
        f"  FfaCudaMergeOp& {name} = *reinterpret_cast<FfaCudaMergeOp*>({name}_storage);"
    )
    source = source.replace(declaration, storage)
path.write_text(source)
print("CUDA 11.3: replaced two constructed shared variables with aligned storage:", path)
