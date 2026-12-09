#!/usr/bin/env bash
# Throwaway: run an MPI program many times at -n 4 and -n 2; a run that outlives the per-run
# deadline is counted as a hang, the stacks of its ranks are dumped with gdb (first few hangs
# only), and the run is killed. The loop never stops early.
#
# usage: loop.sh <label> <iterations> <deadline-seconds> <max-dumps> <binary> [args...]
# env:   MPIEXEC (default mpiexec)
set -u
label=$1 iters=$2 deadline=$3 maxdumps=$4
shift 4
binary=$(readlink -f "$1")
shift
launcher=${MPIEXEC:-mpiexec}
ok=0 fail=0 hang=0 dumps=0 runs=0
log=$(mktemp)

rank_pids() {
  for p in $(pgrep -f "$(basename "${binary}")"); do
    if [ "$(readlink -f "/proc/${p}/exe" 2>/dev/null)" = "${binary}" ]; then echo "${p}"; fi
  done
}

for i in $(seq 1 "${iters}"); do
  for n in 4 2; do
    runs=$((runs + 1))
    "${launcher}" -n "${n}" "${binary}" "$@" >"${log}" 2>&1 &
    pid=$!
    end=$((SECONDS + deadline))
    while kill -0 "${pid}" 2>/dev/null && [ "${SECONDS}" -lt "${end}" ]; do sleep 0.1; done
    if kill -0 "${pid}" 2>/dev/null; then
      hang=$((hang + 1))
      echo "::group::HANG ${label} iteration ${i} n=${n} (after ${deadline}s)"
      cat "${log}"
      if [ "${dumps}" -lt "${maxdumps}" ]; then
        dumps=$((dumps + 1))
        for p in $(rank_pids); do
          r=$(tr '\0' '\n' <"/proc/${p}/environ" | sed -n 's/^OMPI_COMM_WORLD_RANK=//p;s/^PMIX_RANK=//p;s/^PMI_RANK=//p' | head -1)
          echo "----- stack of pid ${p} (rank ${r:-?}), state $(awk '{print $3}' "/proc/${p}/stat")"
          timeout 300 gdb -q -batch -p "${p}" \
            -iex 'set debuginfod enabled on' -ex 'set pagination off' \
            -ex 'thread apply all bt' -ex 'thread 1' -ex 'bt full 6' 2>&1 |
            grep -vE '^\[New LWP|^Downloading|^\[Thread debugging|^Using host libthread|^warning: (could not find|Target and debugger)' |
            head -200
        done
      fi
      echo "::endgroup::"
      for p in $(rank_pids); do kill -9 "${p}" 2>/dev/null; done
      kill -9 "${pid}" 2>/dev/null
      wait "${pid}" 2>/dev/null
      for p in $(rank_pids); do kill -9 "${p}" 2>/dev/null; done
      sleep 1
    else
      rc=0
      wait "${pid}" || rc=$?
      if [ "${rc}" -ne 0 ]; then
        fail=$((fail + 1))
        echo "::group::FAIL ${label} iteration ${i} n=${n} rc=${rc}"
        cat "${log}"
        echo "::endgroup::"
      else
        ok=$((ok + 1))
        if [ "${runs}" -le 2 ]; then cat "${log}"; fi
      fi
    fi
  done
done
echo "SUMMARY ${label}: runs=${runs} ok=${ok} fail=${fail} hang=${hang}"
echo "SUMMARY ${label}: runs=${runs} ok=${ok} fail=${fail} hang=${hang}" >>"${GITHUB_STEP_SUMMARY:-/dev/null}"
