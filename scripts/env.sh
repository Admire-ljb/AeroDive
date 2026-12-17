# Source this file from a shell in the project.
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$root/.venv/bin:$root/.tools:$root/vendor/PyRUA-Lean/third_party/skydive-freefall/target/release:$PATH"
export LD_LIBRARY_PATH="$root/.tools/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$root:$root/vendor/PyRUA-Lean/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
