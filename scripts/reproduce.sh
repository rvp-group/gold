#!/usr/bin/env bash
# Reproduces the paper's results for GOLD from the released weights. Run it in the container, from the repository:
#
#     docker/run.sh scripts/reproduce.sh [--dry-run] [--rescore] <target> [<target> ...]
#
# Targets: each makes the runs its table or figure needs, scores them and prints the comparison with the paper.
#   quick    GOLD on Newer College stairs, upright and tilted by 90 degrees, compared run by run
#   table1   Table I, the evaluation data (ground truth only, no GPU)
#   table2   Table II, R@1 under tilt: GOLD in the three modes on every dataset but NTU VIRAL, and inter-session
#   table3   Table III, upright AUC and R100: GOLD upright on every dataset, the leveled YUTO MMS sequences and the
#            three sensor pairings of NTU VIRAL
#   table4   Table IV, real tilts: GOLD upright on Newer College, the Oxford forests and HeLiPR
#   table5   Table V, ablation: GOLD and the ten variants on the columns of the table, the ranking keys of (b)
#   table6   Table VI, cost: time per query, GPU memory and storage (keep the GPU free of other jobs)
#   table7   Table VII, pose accuracy: GOLD on Newer College, HeLiPR Town03 and KITTI 00
#   appendix Tables VIII to XVIII, in the appendix of the paper: the runs of table2 without the inter-session test,
#            and those of table3
#   figures  Figs. 1 and 5 (need the teacher's weights)
#   tables   Tables I-V and VII-XVIII: every run of the paper
#   all      tables, table6 and figures
#
# Options:
#   --dry-run  print the commands without running them (the runner's own list says which runs are done)
#   --rescore  score every run again, e.g. after repeating a run with a tool's --force
#
# Every step skips what is finished, so the same command resumes after an interruption. The runner is called once
# per variant and sequence: a map is built once per sequence, and its memory is released before the next one.
# Outputs in $GOLD_WORK (runs/, results/), a log of every call in $GOLD_WORK/logs/. Run times and how to read the
# comparison: docs/REPRODUCE.md.

set -Eeuo pipefail

REPOSITORY=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$REPOSITORY"
WORK=${GOLD_WORK:-$REPOSITORY/work}
ABLATION_VARIANTS="netvlad_only no_sensor_augmentation no_distillation teacher_netvlad verifier_plain \
shell_matching_plain_list no_second_list bevplace_shortlist seed_a seed_b"

usage() {
    sed -n '2,/^$/s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"
}

DRY_RUN=0
RESCORE=0
TARGETS=()
for argument in "$@"; do
    case $argument in
        --dry-run) DRY_RUN=1 ;;
        --rescore) RESCORE=1 ;;
        -h | --help) usage; exit 0 ;;
        quick | table[1-7] | appendix | figures | tables | all) TARGETS+=("$argument") ;;
        *) echo "reproduce.sh: unknown target or option '$argument'" >&2; usage >&2; exit 2 ;;
    esac
done
if [ ${#TARGETS[@]} -eq 0 ]; then
    usage >&2
    exit 2
fi

LOG=/dev/null
if [ "$DRY_RUN" = 0 ]; then
    mkdir -p "$WORK/logs"
    LOG=$WORK/logs/reproduce_$(date +%Y%m%d_%H%M%S).log
fi
PLAN=$(mktemp)
CURRENT=""
trap 'rm -f "$PLAN"' EXIT

say() {
    echo "[$(date '+%F %T')] $*" | tee -a "$LOG"
}

on_error() {
    # Report once, from the main shell, not again from the pipeline or substitution the failure happened in.
    [ "$BASH_SUBSHELL" -eq 0 ] || return 0
    say "FAILED (exit status $1): $CURRENT"
    say "Log: $LOG. Fix the cause and run the same command again: what is finished is kept."
}
trap 'on_error $?' ERR

step() {  # step <command> [argument ...]: print the command and run it, unless --dry-run
    CURRENT="$*"
    say "\$ $*"
    if [ "$DRY_RUN" = 0 ]; then
        "$@" 2>&1 | tee -a "$LOG"
    fi
}

# Runs of the runner selected by <variants> <datasets> <modes> <sequences> ("" for no restriction), one call per
# variant and sequence with runs to do. The runner's --list gives the selected runs and whether each is done.
run_selection() {
    local variants=$1 datasets=$2 modes=$3 sequences=$4
    local filters=(--variant $variants)
    [ -z "$datasets" ] || filters+=(--dataset $datasets)
    [ -z "$sequences" ] || filters+=(--sequence $sequences)
    [ -z "$modes" ] || filters+=(--mode $modes)
    CURRENT="python tools/run_place_recognition.py ${filters[*]} --list"
    python tools/run_place_recognition.py "${filters[@]}" --list 2>&1 > "$PLAN" | tee -a "$LOG" >&2
    local variant dataset sequence pending total
    while read -r variant dataset sequence pending total <&3; do
        if [ "$pending" = 0 ]; then
            say "done: $variant $dataset/$sequence, all $total selected modes"
        else
            step python tools/run_place_recognition.py --variant "$variant" --dataset "$dataset" \
                --sequence "$sequence" ${modes:+--mode $modes}
        fi
    done 3< <(awk '
        /^[a-z0-9_]+ [^ ]+\/[^ ]+\/[^ ]+: (done|to run)/ {
            split($2, part, "/")
            key = $1 " " part[1] " " part[2]
            if (!(key in total)) order[++count] = key
            total[key]++
            if ($3 != "done") pending[key]++
        }
        END { for (i = 1; i <= count; i++) print order[i], pending[order[i]] + 0, total[order[i]] }' "$PLAN")
}

has_target() {
    local wanted target
    for target in "${TARGETS[@]}"; do
        for wanted in "$@"; do
            if [ "$target" = "$wanted" ]; then
                return 0
            fi
        done
    done
    return 1
}

# The runs: every run of the paper for tables and all, otherwise the union of the targets' selections.
SELECTIONS=()
if has_target tables all; then
    SELECTIONS+=("all|||")
else
    if has_target quick; then
        SELECTIONS+=("gold|newer_college|upright tilt90|stairs")
    fi
    if has_target table2 appendix; then
        SELECTIONS+=("gold|newer_college oxford_forests helipr kitti|upright tilt30 tilt90|"
                     "gold|yuto_mms|upright tilt30 tilt90|B C")
    fi
    if has_target table3 appendix; then
        SELECTIONS+=("gold||upright hh vv hv|")
    fi
    if has_target table4; then
        SELECTIONS+=("gold|newer_college oxford_forests helipr|upright|")
    fi
    if has_target table5; then
        SELECTIONS+=("gold|newer_college|upright tilt90|" "gold|oxford_forests helipr|upright|" "gold|kitti|tilt90|"
                     "$ABLATION_VARIANTS|||")
    fi
    if has_target table7; then
        SELECTIONS+=("gold|newer_college|upright|" "gold|helipr|upright|town03_vlp16" "gold|kitti|upright tilt90|")
    fi
fi
FORCE=()
if [ "$RESCORE" = 1 ]; then
    FORCE=(--force)
fi

say "GOLD reproduction: ${TARGETS[*]} (work root $WORK)"
if [ "$DRY_RUN" = 0 ]; then
    say "log: $LOG"
fi
if has_target table5 tables figures all && [ ! -f "${GOLD_UTONIA_CKPT:-}" ]; then
    say "warning: the teacher's weights are not there (GOLD_UTONIA_CKPT, docs/INSTALL.md): the runs of" \
        "teacher_netvlad (table5, tables, all) and the figures will stop for them"
fi
for selection in ${SELECTIONS[@]+"${SELECTIONS[@]}"}; do
    IFS='|' read -r variants datasets modes sequences <<< "$selection"
    run_selection "$variants" "$datasets" "$modes" "$sequences"
done
if has_target table2 tables all; then
    CURRENT="python tools/run_inter_session.py --list"
    python tools/run_inter_session.py --list 2>&1 > "$PLAN" | tee -a "$LOG" >&2
    if grep -q ': to run$' "$PLAN"; then
        step python tools/run_inter_session.py
    else
        say "done: gold helipr/inter_session, all 3 modes"
    fi
fi
if has_target table5 tables all; then
    step python tools/derive_rankings.py ${FORCE[@]+"${FORCE[@]}"}
fi
if has_target quick table1 table2 table3 table4 table5 table7 appendix tables all; then
    step python tools/evaluate.py ${FORCE[@]+"${FORCE[@]}"}
fi
if has_target table4 tables all; then
    step python tools/evaluate_real_tilts.py ${FORCE[@]+"${FORCE[@]}"}
fi
if has_target table7 tables all; then
    step python tools/evaluate_pose.py ${FORCE[@]+"${FORCE[@]}"}
fi
if has_target table6 all; then
    step python tools/measure_cost.py
fi
if has_target figures all; then
    step python tools/figure_teaser.py
    step python tools/figure_invariance.py
fi
if has_target quick; then
    step python scripts/compare_sequences.py --variant gold --dataset newer_college --sequence stairs
fi
if has_target table1 table2 table3 table4 table5 table6 table7 appendix tables all; then
    step python tools/make_tables.py
fi
if [ "$DRY_RUN" = 1 ]; then
    say "dry run: nothing was run"
else
    say "finished: ${TARGETS[*]}; results in $WORK/results"
fi
