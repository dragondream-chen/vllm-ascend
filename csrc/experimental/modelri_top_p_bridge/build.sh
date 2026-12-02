#!/usr/bin/env bash
# Build this standalone module for the active Python and CANN installation.
set -euo pipefail

usage() {
    echo "Usage: bash build.sh [--cann-root DIR] [--target PYTHON_IMPORT_DIR]"
}

here=$(cd -- "$(dirname -- "$0")" && pwd)
cann_root=${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-}}
target=$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
while (( $# )); do
    case "$1" in
        --cann-root) cann_root=${2:?Missing CANN root}; shift 2 ;;
        --target) target=${2:?Missing Python import directory}; shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done

if [[ -z $cann_root ]]; then
    echo "Load the target CANN environment or pass --cann-root." >&2
    exit 2
fi
cann_arch="$cann_root/$(uname -m)-linux"
if [[ ! -r $cann_arch/include/acl/acl.h || ! -r $cann_arch/lib64/libopapi.so ]]; then
    echo "CANN development headers and libopapi are required under $cann_arch." >&2
    exit 2
fi

mkdir -p -- "$target"
staging=$(mktemp -d "$target/.modelri-build.XXXXXXXX")
trap 'rm -f -- "$staging/libmodelri_top_p_bridge.so"; rmdir -- "$staging"' EXIT
library="$staging/libmodelri_top_p_bridge.so"
MODELRI_CANN_ROOT="$cann_root" DSV41_MODELRI_BUILD_OUTPUT="$library" bash "$here/build_r207.sh"

# Check library resolution and dispatch registration before installing.
python - "$library" <<'PY'
import sys
import torch
import torch_npu  # noqa: F401

torch.ops.load_library(sys.argv[1])
for op in ("warmup", "select_fallback", "close"):
    name = f"dsv41_modelri::{op}"
    assert torch._C._dispatch_has_kernel_for_dispatch_key(name, "PrivateUse1"), name
PY

package="$target/modelri_top_p_bridge"
mkdir -p -- "$package"
install -m 644 -- "$here/__init__.py" "$here/test_bridge.py" "$here/test_bridge_bounded.py" "$package"
mv -f -- "$library" "$package/libmodelri_top_p_bridge.so"
echo "Installed modelri_top_p_bridge in $target"
