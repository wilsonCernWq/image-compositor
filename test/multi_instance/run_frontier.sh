#!/usr/bin/env bash
# Usage:
#   run_frontier.sh [--build-dir DIR] [--artifact-dir NEW_DIR]
#                   [--skip-build] [--launcher auto|srun|local]
#                   [--cpus N]
#
# The caller owns module/environment setup.  On Frontier, source the parent
# checkout's env.sh first and run inside an allocation.  With --launcher auto,
# srun is used inside an allocation and direct execution is used otherwise.
# Artifact directories are never overwritten.
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
compositor_root=$(cd "${script_dir}/../.." && pwd)
parent_root=$(cd "${compositor_root}/.." && pwd)

build_dir="${compositor_root}/build"
artifact_dir=""
skip_build=0
launcher=auto
cpu_count=8

usage() {
  sed -n '1,36p' "${BASH_SOURCE[0]}"
}

while (($#)); do
  case "$1" in
    --build-dir)
      build_dir=$2
      shift 2
      ;;
    --artifact-dir)
      artifact_dir=$2
      shift 2
      ;;
    --skip-build)
      skip_build=1
      shift
      ;;
    --launcher)
      launcher=$2
      shift 2
      ;;
    --cpus)
      cpu_count=$2
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

build_dir=$(realpath -m "${build_dir}")
if [[ -z "${artifact_dir}" ]]; then
  artifact_dir=$(mktemp -d "${TMPDIR:-/tmp}/image-compositor-multi-instance.XXXXXX")
else
  artifact_dir=$(realpath -m "${artifact_dir}")
  if [[ -e "${artifact_dir}" ]]; then
    echo "artifact directory already exists; refusing to overwrite: ${artifact_dir}" >&2
    exit 2
  fi
  mkdir -p "${artifact_dir}"
fi

if ((skip_build == 0)); then
  LEGION_DIR="${parent_root}/legion" \
  LG_RT_DIR="${parent_root}/legion/runtime" \
  cmake -S "${compositor_root}" -B "${build_dir}" \
    -DIMAGE_COMPOSITOR_BUILD_TESTS=ON \
    -DBUILD_WITH_CUDA=OFF \
    -DIMAGE_COMPOSITOR_LEGION_BUILD="${parent_root}/legion/language/build" \
    -DIMAGE_COMPOSITOR_ROCM_ROOT="${ROCM_PATH:-/opt/rocm-7.1.1}"
  cmake --build "${build_dir}" \
    --target image_compositor_multi_instance_test \
    -j "${BUILD_THREADS:-16}"
fi

executable="${build_dir}/test/multi_instance/image_compositor_multi_instance_test"
if [[ ! -x "${executable}" ]]; then
  echo "test executable is missing: ${executable}" >&2
  exit 2
fi

# Match the checkout's established Frontier/GASNet OFI launcher settings.  A
# caller may override any value before invoking this script.
export FI_MR_CACHE_MONITOR="${FI_MR_CACHE_MONITOR:-memhooks}"
export FI_CXI_RX_MATCH_MODE="${FI_CXI_RX_MATCH_MODE:-software}"
export GASNET_OFI_DEVICE_0="${GASNET_OFI_DEVICE_0:-cxi2}"
export GASNET_OFI_DEVICE_1="${GASNET_OFI_DEVICE_1:-cxi1}"
export GASNET_OFI_DEVICE_2="${GASNET_OFI_DEVICE_2:-cxi3}"
export GASNET_OFI_DEVICE_3="${GASNET_OFI_DEVICE_3:-cxi0}"
export GASNET_OFI_DEVICE_TYPE="${GASNET_OFI_DEVICE_TYPE:-Node}"
export GASNET_OFI_RECEIVE_BUFF_SIZE="${GASNET_OFI_RECEIVE_BUFF_SIZE:-8M}"
export GASNET_BACKTRACE="${GASNET_BACKTRACE:-1}"

case "${launcher}" in
  auto)
    if [[ -n "${SLURM_JOB_ID:-}" ]] && command -v srun >/dev/null 2>&1; then
      launch=(srun --nodes=1 --ntasks=1 --cpus-per-task="$((cpu_count + 4))" --cpu-bind=cores)
    else
      launch=()
    fi
    ;;
  srun)
    if [[ -z "${SLURM_JOB_ID:-}" ]]; then
      echo "--launcher srun requires an active Slurm allocation" >&2
      exit 2
    fi
    launch=(srun --nodes=1 --ntasks=1 --cpus-per-task="$((cpu_count + 4))" --cpu-bind=cores)
    ;;
  local)
    launch=()
    ;;
  *)
    echo "--launcher must be auto, srun, or local" >&2
    exit 2
    ;;
esac

raw_prefix="${artifact_dir}/legion_prof_%"
run_log="${artifact_dir}/run.log"
# A verification failure already preserves the program log and profiler input;
# multi-gigabyte core files are not useful runner artifacts.  Developers doing
# an interactive debugger run can invoke the binary directly with their own
# core limit instead.
ulimit -c 0
set +e
"${launch[@]}" "${executable}" \
  -ll:networks none \
  -ll:cpu "${cpu_count}" \
  -ll:util 2 \
  -ll:csize 2048 \
  -lg:prof 1 \
  -lg:prof_logfile "${raw_prefix}.gz" \
  2>&1 | tee "${run_log}"
test_status=${PIPESTATUS[0]}
set -e
if ((test_status != 0)); then
  echo "integration binary failed with status ${test_status}; artifacts: ${artifact_dir}" >&2
  exit "${test_status}"
fi
if ! grep -Fxq "MULTI_INSTANCE_TEST_PASS" "${run_log}"; then
  echo "integration binary exited zero without the exact PASS marker" >&2
  exit 1
fi

prof_logs=("${artifact_dir}"/legion_prof_*.gz)
if [[ ! -e "${prof_logs[0]}" ]]; then
  echo "Legion profiling produced no raw logs in ${artifact_dir}" >&2
  exit 1
fi

profile_dir="${artifact_dir}/legion_prof"
rust_prof="${parent_root}/legion/tools/legion_prof_rs/target/release/legion_prof"
if [[ -x "${rust_prof}" ]]; then
  # This runtime writes the current binary-profiler header, including a
  # LEGION_VERSION line.  The matching Rust parser understands that header and
  # can emit the legacy TSV layout consumed by the overlap checker.
  "${rust_prof}" legacy -o "${profile_dir}" "${prof_logs[@]}"
else
  python_bin="${PYTHON:-}"
  for candidate in "${python_bin}" /usr/bin/python3.11 python3; do
    [[ -n "${candidate}" ]] || continue
    if command -v "${candidate}" >/dev/null 2>&1 && \
       "${candidate}" -c 'import sys; raise SystemExit(sys.version_info < (3, 7))' \
         >/dev/null 2>&1; then
      python_bin=${candidate}
      break
    fi
  done
  if [[ -z "${python_bin}" ]]; then
    echo "Legion Prof requires the Rust parser or Python >= 3.7" >&2
    exit 2
  fi

  has_version_line=$("${python_bin}" - "${prof_logs[0]}" <<'PY'
import gzip
import sys

with gzip.open(sys.argv[1], "rb") as stream:
    stream.readline()
    second_line = stream.readline().decode("utf-8", errors="replace").strip()
print("yes" if second_line.startswith("legion-") else "no")
PY
  )
  if [[ "${has_version_line}" == yes ]]; then
    echo "current Legion Prof format requires ${rust_prof}; build the checkout's legion_prof_rs tool" >&2
    exit 2
  fi

  # Compatibility fallback for older raw logs whose preamble is supported by
  # the legacy Python profiler.
  "${python_bin}" "${parent_root}/legion/tools/legion_prof.py" \
    -o "${profile_dir}" "${prof_logs[@]}"
fi

python_bin="${PYTHON:-}"
for candidate in "${python_bin}" /usr/bin/python3.11 python3; do
  [[ -n "${candidate}" ]] || continue
  if command -v "${candidate}" >/dev/null 2>&1 && \
     "${candidate}" -c 'import sys; raise SystemExit(sys.version_info < (3, 7))' \
       >/dev/null 2>&1; then
    python_bin=${candidate}
    break
  fi
done
if [[ -z "${python_bin}" ]]; then
  echo "overlap checker requires Python >= 3.7; set PYTHON to a suitable interpreter" >&2
  exit 2
fi

"${python_bin}" "${script_dir}/check_legion_prof_overlap.py" \
  "${profile_dir}" | tee "${artifact_dir}/overlap.log"

echo "MULTI_INSTANCE_FRONTIER_PASS"
echo "artifacts=${artifact_dir}"
