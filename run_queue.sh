#!/usr/bin/env bash
# run_queue.sh -- every GPU run of the article, one after another.
#
#   bash run_queue.sh A          # one group
#   bash run_queue.sh A C        # several, in that order
#   bash run_queue.sh list       # print the jobs and stop
#
# Run it from the solver folder (the one that holds scripts/ and
# electrosphere/). Each job writes results/<name>.npz and logs/<name>.log.
# A job whose output is already complete is skipped, so after a pod restart
# just start the same command again. A half-finished job starts over.
#
# Groups, and what each one gives in the article
#   A  production, T = 3 6 7 9, z_max = 120        Figures 3 and 5-11, inflation and mean energy in Table 1
#   B  the same four with collisions               collisional suppression in Table 1
#   C  momentum sweep at T = 3, z_max = 40          evolved rate in Figures 4 and 12 and in Table 1
#   D  momentum sweep at T = 6 7 9, z_max = 40      the other evolved rates in Figure 12 and Table 1
#   E  box-size test at T = 9, z_max = 250          is the evolved rate set by the box?
#   F  production at T = 3 and 9 only               the blocking mechanism, cheaper than A
#   L  long runs to t = 50, T = 3 6 7 9, z_max = 80 where the evolved rate settles (not used in the article)

set -u
mkdir -p results logs results/sweep results/long

PROD="--zmax 120 --Nz 1536 --Np 512 --Np_perp 128 --t_end 17 --dt 2e-3 --snap_dt 0.5 --seed_outflow --scheme spline"
SWEEP="--zmax 40 --Nz 512 --Np_perp 128 --t_end 17 --dt 2e-3 --snap_dt 0.5 --seed_outflow --scheme spline"

jobs_for() {
  case "$1" in
    A) for T in 3 6 7 9; do echo "run_T${T}_z120|--T $T $PROD"; done ;;
    B) for T in 3 6 7 9; do echo "run_T${T}_z120_coll|--T $T $PROD --collisions"; done ;;
    C) for N in 31 61 121 241 400 512; do echo "sweep/run_T3_Np${N}|--T 3 --Np $N $SWEEP"; done ;;
    D) for T in 6 7 9; do for N in 31 61 121 241 400 512; do
         echo "sweep/run_T${T}_Np${N}|--T $T --Np $N $SWEEP"; done; done ;;
    L) for T in 3 6 7 9; do
         echo "long/run_T${T}_z80_t50|--T $T --zmax 80 --Nz 1024 --Np 512 --Np_perp 128 --t_end 50 --dt 2e-3 --snap_dt 0.5 --seed_outflow --scheme spline"; done ;;
    F) for T in 3 9; do echo "run_T${T}_z120|--T $T $PROD"; done ;;
    E) echo "run_T9_z250|--T 9 --zmax 250 --Nz 3200 --Np 512 --Np_perp 128 --t_end 17 --dt 2e-3 --snap_dt 0.5 --seed_outflow --scheme spline" ;;
    *) echo "unknown group $1" >&2 ;;
  esac
}

is_done() {
  python3 - "$1" <<'EOF' 2>/dev/null
import sys, numpy as np
try:
    sys.exit(0 if bool(np.load(sys.argv[1])['complete']) else 1)
except Exception:
    sys.exit(1)
EOF
}

if [ "${1:-}" = "list" ] || [ $# -eq 0 ]; then
  for g in A B C D E F L; do echo "group $g"; jobs_for $g | sed 's/^/   /'; done
  exit 0
fi

for g in "$@"; do
  jobs_for "$g" | while IFS='|' read -r name args; do
    out="results/${name}.npz"
    log="logs/$(basename "$name").log"
    if is_done "$out"; then
      echo "$(date '+%F %T')  skip   $name, already complete"
      continue
    fi
    echo "$(date '+%F %T')  start  $name"
    # shellcheck disable=SC2086
    python3 scripts/run_production.py $args --out "$out" > "$log" 2>&1
    if is_done "$out"; then
      echo "$(date '+%F %T')  done   $name"
    else
      echo "$(date '+%F %T')  FAILED $name, see $log"
    fi
  done
done
echo "$(date '+%F %T')  queue finished"
