#!/usr/bin/env bash
set -eo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
cann=${MODELRI_CANN_ROOT:-/usr/local/Ascend/cann-9.3.0.P257}
cannarch=$cann/$(uname -m)-linux
if [[ -f /usr/local/Ascend/cann/set_env.sh ]]; then source /usr/local/Ascend/cann/set_env.sh; fi
mapfile -t dirs < <(TORCH_DEVICE_BACKEND_AUTOLOAD=0 python - <<'PY'
import importlib.util,sysconfig,torch
from pathlib import Path
print(Path(torch.__file__).parent)
print(Path(importlib.util.find_spec("torch_npu").origin).parent)
print(int(torch._C._GLIBCXX_USE_CXX11_ABI))
print(sysconfig.get_path("include"))
PY
)
torchdir=${dirs[0]}
npudir=${dirs[1]}
out=${DSV41_MODELRI_BUILD_OUTPUT:-$here/libmodelri_top_p_bridge.so}
g++ -std=c++17 -O2 -g0 -shared -fPIC -D_GLIBCXX_USE_CXX11_ABI="${dirs[2]}" \
    -I"$torchdir/include" -I"$torchdir/include/torch/csrc/api/include" -I"$npudir/include" \
    -I"${dirs[3]}" -I"$cannarch/include" -I"$cann/include" "$here/bridge.cpp" \
    -L"$torchdir/lib" -L"$npudir/lib" -L"$cannarch/lib64" \
    -Wl,-rpath,"$torchdir/lib:$npudir/lib:$cannarch/lib64" -Wl,--allow-shlib-undefined \
    -ltorch_npu -ltorch_cpu -lc10 -lopapi -lnnopbase -lascendcl -o "$out"
echo "Built $out"
