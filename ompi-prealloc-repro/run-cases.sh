#!/bin/bash
# Run the prealloc_repro cases on one CI leg and print one OUTCOME line per case.
# Usage: run-cases.sh <family: openmpi|mpich> <binary>
# Env: LAUNCH (launcher command, word-split), RACE_LAUNCHES, RACE_ITERS.
set -u
family=$1
bin=$2
read -r -a launch <<<"${LAUNCH}"
export TMPDIR="${RUNNER_TEMP:-/tmp}"
# As in ci/run-native-scenarios.sh: allow 4 ranks on a runner with fewer cores.
export OMPI_MCA_rmaps_base_oversubscribe=1
export PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe

summary=()
run_case() { # <label> <n> <args...>
  local label=$1 n=$2
  shift 2
  local log rc=0
  log=$(mktemp)
  timeout -k 5 120 "${launch[@]}" -n "${n}" "${bin}" "$@" >"${log}" 2>&1 || rc=$?
  echo "::group::${label} (-n ${n} $*) rc=${rc}"
  cat "${log}"
  echo "::endgroup::"
  local fails retries results notes ubcast setsize
  fails=$(LC_ALL=C sed -n 's/^FAIL rank \([0-9]*\):.*returned \([0-9-]*\) .*/\1:\2/p' "${log}" | sort | tr '\n' ' ')
  retries=$(LC_ALL=C sed -n 's/^RETRY rank \([0-9]*\):.*returned \([0-9-]*\) (class.*again returned \([0-9-]*\)$/\1:\2->\3/p' "${log}" | sort | tr '\n' ' ')
  results=$(grep -a -c '^RESULT ' "${log}")
  notes=$(grep -a '^NOTE rank' "${log}" | sed 's/.*= //' | sort | uniq -c | tr -s ' ' | tr '\n' ';')
  ubcast=$(LC_ALL=C sed -n 's/^USERBCAST rank \([0-9]*\): .* delivered \([0-9-]*\)$/\1:\2/p' "${log}" | sort | tr '\n' ' ')
  setsize=$(LC_ALL=C sed -n 's/^SETSIZE rank \([0-9]*\): .* returned \([0-9-]*\)$/\1:\2/p' "${log}" | sort | tr '\n' ' ')
  local line="OUTCOME ${label}: rc=${rc} results=${results}/${n} fails=[${fails% }] retries=[${retries% }] size_notes=[${notes}] user_bcast=[${ubcast% }] setsize=[${setsize% }]"
  echo "${line}"
  summary+=("${line}")
  rm -f "${log}"
}

run_case delay-rank2-n4 4 delay 2
run_case delay-all-n4 4 delay -1
run_case retry-all-n4 4 retry -1
run_case retry-rank2-n4 4 retry 2
run_case nogrow-all-n4 4 nogrow -1
run_case selfcomm-all-n4 4 self -1
run_case delay-rank1-n2 2 delay 1
run_case userbcast-all-n4 4 userbcast -1
run_case userbcast-rank2-n4 4 userbcast 2
# The value the late rank receives in MPI_File_set_size's first broadcast: a 4-byte 0 written
# over the low half of the 8-byte size leaves 2^32 unchanged and turns 2^32 + 64 into 2^32.
run_case setsize-2p32-rank2-n4 4 setsize 2 4294967296
run_case setsize-2p32plus64-rank2-n4 4 setsize 2 4294967360

if [ "${family}" = openmpi ]; then
  romio=$(ompi_info | LC_ALL=C sed -n 's/.*MCA io: \(romio[0-9]*\).*/\1/p' | head -n 1)
  echo "ROMIO component of this Open MPI: '${romio}'"
  if [ -n "${romio}" ]; then
    OMPI_MCA_io=${romio} run_case "romio(${romio})-delay-all-n4" 4 delay -1
    OMPI_MCA_io=${romio} run_case "romio(${romio})-delay-rank2-n4" 4 delay 2
    OMPI_MCA_io=${romio} run_case "romio(${romio})-userbcast-all-n4" 4 userbcast -1
  fi
  # Which io / fs / coll / pml components the delayed case selects.
  vlog=$(mktemp)
  timeout -k 5 120 "${launch[@]}" -n 4 \
    --mca io_base_verbose 100 --mca fs_base_verbose 100 --mca coll_base_verbose 10 \
    --mca pml_base_verbose 10 "${bin}" delay 2 >"${vlog}" 2>&1 || true
  echo "::group::component selection (verbose run of delay-rank2-n4)"
  grep -a -E 'io:base|fs:base|select|Selected|selected|coll:base:comm_select|comm_query|priority|FAIL' "${vlog}" | head -n 400
  echo "::endgroup::"
  rm -f "${vlog}"
fi

# The intermittent form: no sleep, RACE_LAUNCHES launches of RACE_ITERS iterations each,
# once on an idle runner and once with 4 busy loops competing for the cores.
race() { # <label> <mode: race | racebcast>
  local ok=0 fail=0 hang=0 other=0 bcast=0 i rc log
  for i in $(seq 1 "${RACE_LAUNCHES}"); do
    log=$(mktemp)
    rc=0
    timeout -k 5 60 "${launch[@]}" -n 4 "${bin}" "$2" "${RACE_ITERS}" >"${log}" 2>&1 || rc=$?
    if [ "${rc}" -eq 0 ] && [ "$(grep -a -c '^RESULT ' "${log}")" -eq 4 ]; then
      ok=$((ok + 1))
    elif grep -a -q '^RACEBCAST ' "${log}"; then
      bcast=$((bcast + 1))
      echo "$2 $1 launch ${i}: $(grep -a '^RACEBCAST ' "${log}" | tr '\n' '|')"
    elif grep -a -q '^FAIL ' "${log}"; then
      fail=$((fail + 1))
      echo "$2 $1 launch ${i}: $(grep -a '^FAIL ' "${log}" | tr '\n' '|')"
    elif [ "${rc}" -eq 124 ] || [ "${rc}" -eq 137 ]; then
      hang=$((hang + 1))
      echo "$2 $1 launch ${i}: timed out (rc=${rc})"
    else
      other=$((other + 1))
      echo "$2 $1 launch ${i}: rc=${rc}"
      tail -n 20 "${log}"
    fi
    rm -f "${log}"
  done
  local line="OUTCOME $2-$1-n4 (${RACE_LAUNCHES}x${RACE_ITERS} iterations): ok=${ok} wrong_bcast=${bcast} set_size_fail=${fail} timeout=${hang} other=${other}"
  echo "${line}"
  summary+=("${line}")
}
for m in ${RACE_MODES:-race}; do race idle "${m}"; done
pids=()
for _ in 1 2 3 4; do
  (while :; do :; done) &
  pids+=($!)
done
for m in ${RACE_MODES:-race}; do race loaded "${m}"; done
kill "${pids[@]}" 2>/dev/null || true

echo "===== SUMMARY (${family}) ====="
printf '%s\n' "${summary[@]}"
