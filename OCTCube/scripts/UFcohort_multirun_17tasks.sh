#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1gb
#SBATCH --partition=hpg-turin
#SBATCH --time=01:00:00
#SBATCH --output=%x.%j.out
#SBATCH --account=ruogu.fang
#SBATCH --qos=ruogu.fang

# Submit one sbatch per task for the 17 UF benchmark tasks (main 6 + add 9 + systemic 2; no PD, no *_filtered / *_fbinary).
# This only submits jobs, so run it directly on the login node with `bash` (run from the OCTCube repo root).
#
# Positional interface:  SCRIPT MODEL Eval_score SUBSETNUM ADDCMD [group]
#   SCRIPT      per-task script (takes: STUDY MODEL Num_CLASS Eval_score TASK_MODE SUBSETNUM ADDCMD)
#   ADDCMD      appended to the python command AND to the task / output-dir name; "-" or "" = none
#   group       all (default) | main | add | sys | todo_octcube_lp | todo_octcubeir_lp
#               todo_* = add 9 + systemic 2 (the tasks that still lack a linear-probe run)
# Linear probing: ADDCMD=--freeze_extractor. The per-task scripts put ADDCMD (no separator) at the end of TASK, so
# the output dir / wandb run name become (the trailing "/" of TASK turns into "_" + timestamp in the wandb name):
#   UFcohort_<STUDY>_IRB2024_v5_<3D_st_flash_attn_nodrop | Dual-style tag>_subtr<SUBSETNUM>_<TASK_MODE>--freeze_extractor/
#
# OCTCube (3D OCT, OCTCube.pth), 11 remaining linear-probe tasks:
#bash scripts/UFcohort_multirun_17tasks.sh scripts/finetune_UFcohort_IRB2024v5.sh flash_attn_vit_large_patch16 AUC 0 --freeze_extractor todo_octcube_lp
# OCTCube-IR joint dual model, 11 remaining linear-probe tasks:
#bash scripts/UFcohort_multirun_17tasks.sh scripts/finetune_UFcohort_IRB2024v5_OCTCubeIR.sh flash_attn_vit_large_patch16 AUC 0 --freeze_extractor todo_octcubeir_lp
# OCTCube-IR single towers (inputs of the late-fusion dual eval), all 17 tasks each:
#bash scripts/UFcohort_multirun_17tasks.sh scripts/finetune_UFcohort_IRB2024v5_OCT_OCTCubeIR.sh flash_attn_vit_large_patch16 AUC 0 --freeze_extractor all
#bash scripts/UFcohort_multirun_17tasks.sh scripts/finetune_UFcohort_IRB2024v5_IR_OCTCubeIR.sh  flash_attn_vit_large_patch16 AUC 0 --freeze_extractor all
#
# Diabetes is about 7x larger than AMD. With the joint OCTCube-IR script (100 epochs) a frozen-extractor run is projected at
# about 70 h, i.e. at the 72 h limit, and the existing Diabetes fine-tuning result of that model was produced with the 10-epoch
# copy finetune_UFcohort_IRB2024v5_OCTCubeIR_tmp.sh. So for SCRIPT=finetune_UFcohort_IRB2024v5_OCTCubeIR.sh the Diabetes job is
# sent to that 10-epoch script by default. Environment overrides:
#   DIABETES_SCRIPT=<per-task script>   script used for Diabetes_all_split only (e.g. DIABETES_SCRIPT=$SCRIPT to force 100 epochs,
#                                       or scripts/finetune_UFcohort_IRB2024v5_diabete.sh = the 5-epoch OCTCube fine-tuning recipe)
#   SBATCH_EXTRA="--time=120:00:00"     extra sbatch options for every job
#   DRY_RUN=1                           print the sbatch lines only (all checks are still made)
#
# Every sbatch goes through scripts/slurm_guard.py, so the command can simply be re-run: a task whose job (same job
# name) is queued/running, whose wandb run (project OCTCubeM, name = TASK with "/" -> "_" + "_<YYYYmmdd_HHMMSS>",
# matched exactly, so --freeze_extractor and fine-tuning runs and DR / DR_binary are never confused) is running, or
# which finished on wandb with test_auc_roc is skipped; failed/crashed runs are resubmitted. A task over a
# GUARD_MAX_* cap you set (none by default) is held and reported; re-run later to continue.
#   GUARD=0 (plain sbatch)  GUARD_FORCE=1 (resubmit anyway)  GUARD_WANDB=0  GUARD_LIMIT=0  GUARD_ON_LIMIT=hold|wait
#   GUARD_MAX_GPUS/CPUS/MEM/JOBS/SUBMIT (caps you set; none = no limit)  GUARD_PYTHON (default python3)  GUARD_WANDB_PYTHON (python with wandb)

SCRIPT=${1:?"usage: bash $0 SCRIPT [MODEL] [Eval_score] [SUBSETNUM] [ADDCMD] [group: all|main|add|sys|todo_octcube_lp|todo_octcubeir_lp]"}
MODEL=${2:-"flash_attn_vit_large_patch16"}
Eval_score=${3:-"AUC"}
SUBSETNUM=${4:-0} # 0, 500, 1000
ADDCMD=${5:-""}
GROUP=${6:-"all"}
if [ "$ADDCMD" = "-" ]; then ADDCMD=""; fi

MAIN_DATASETS=(AMD_all_split Cataract_all_split DR_all_split Glaucoma_all_split DR_binary_all_split Glaucoma_binary_all_split)
MAIN_CLASSES=(2 2 6 6 2 2)
MAIN_MODES=(binary_cls binary_cls multi_cls multi_cls binary_cls binary_cls)
ADD_DATASETS=(DME_all_split CSR_all_split Drusen_all_split ERM_all_split MH_all_split CRVO_CRAO_all_split PVD_all_split RNV_all_split DME_binary_all_split)
ADD_CLASSES=(5 2 2 2 2 2 2 2 2)
ADD_MODES=(multi_cls binary_cls binary_cls binary_cls binary_cls binary_cls binary_cls binary_cls binary_cls)
SYS_DATASETS=(Diabetes_all_split DKD_all_split)
SYS_CLASSES=(2 2)
SYS_MODES=(binary_cls binary_cls)
case "$GROUP" in
    all)  DATASETS=("${MAIN_DATASETS[@]}" "${ADD_DATASETS[@]}" "${SYS_DATASETS[@]}")
          CLASSES=("${MAIN_CLASSES[@]}" "${ADD_CLASSES[@]}" "${SYS_CLASSES[@]}")
          TASK_MODES=("${MAIN_MODES[@]}" "${ADD_MODES[@]}" "${SYS_MODES[@]}") ;;
    main) DATASETS=("${MAIN_DATASETS[@]}"); CLASSES=("${MAIN_CLASSES[@]}"); TASK_MODES=("${MAIN_MODES[@]}") ;;
    add)  DATASETS=("${ADD_DATASETS[@]}");  CLASSES=("${ADD_CLASSES[@]}");  TASK_MODES=("${ADD_MODES[@]}") ;;
    sys)  DATASETS=("${SYS_DATASETS[@]}");  CLASSES=("${SYS_CLASSES[@]}");  TASK_MODES=("${SYS_MODES[@]}") ;;
    todo_octcube_lp|todo_octcubeir_lp)
          # main 6 already have a linear-probe run for both models -> add 9 + systemic 2
          DATASETS=("${ADD_DATASETS[@]}" "${SYS_DATASETS[@]}")
          CLASSES=("${ADD_CLASSES[@]}" "${SYS_CLASSES[@]}")
          TASK_MODES=("${ADD_MODES[@]}" "${SYS_MODES[@]}") ;;
    *) echo "ERROR: group must be all|main|add|sys|todo_octcube_lp|todo_octcubeir_lp (got '$GROUP')" >&2; exit 1 ;;
esac

# short job-name tag derived from the per-task script name
JT=$(basename "$SCRIPT" .sh); JT=${JT#finetune_UFcohort_IRB2024v5}
LPTAG=""
case "$ADDCMD" in *freeze_extractor*) LPTAG="_lp" ;; esac

if [ -z "${DIABETES_SCRIPT:-}" ]; then
    case "$(basename "$SCRIPT")" in
        finetune_UFcohort_IRB2024v5_OCTCubeIR.sh) DIABETES_SCRIPT="$(dirname "$SCRIPT")/finetune_UFcohort_IRB2024v5_OCTCubeIR_tmp.sh" ;;
        *) DIABETES_SCRIPT="$SCRIPT" ;;
    esac
fi
read -r -a SB_EXTRA <<< "${SBATCH_EXTRA:-}"
export DRY_RUN=${DRY_RUN:-0}

# ---- submission guard (scripts/slurm_guard.py) -----------------------------------------------------------------------
GUARD_PY=${GUARD_PY:-"$(dirname "$0")/slurm_guard.py"}
guard() { "${GUARD_PYTHON:-python3}" "$GUARD_PY" "$@"; }
export GUARD_RUN_ID="run$$-$(date +%s)"   # one id per launcher run: GUARD_MAX_SUBMIT and DRY_RUN totals count this run only
rx_escape() { printf '%s' "$1" | sed 's/[][\.*^$+?(){}|]/\\&/g'; }
G_SUB=0; G_FIN=0; G_RUN=0; G_HELD=0; G_FAIL=0; G_STOP=""
guard_count() {  # $1 = exit code of slurm_guard.py; returns 1 when the launcher must stop
    case "$1" in
        0)  G_SUB=$((G_SUB + 1)) ;;
        10) G_FIN=$((G_FIN + 1)) ;;
        11) G_RUN=$((G_RUN + 1)) ;;
        20) G_HELD=$((G_HELD + 1)) ;;   # over a GUARD_MAX_* cap you set: reported, go on with the next task
        40) G_FAIL=$((G_FAIL + 1)) ;;
        *)  G_FAIL=$((G_FAIL + 1)); G_STOP="guard error (exit $1)"; return 1 ;;
    esac
}
guard_summary() {
    local verb=submitted; [ "$DRY_RUN" = "1" ] && verb="would submit"
    local msg="SUMMARY: $verb $G_SUB | skipped finished $G_FIN | skipped running/queued $G_RUN | held by cap $G_HELD"
    [ "$G_FAIL" -gt 0 ] && msg="$msg | failed $G_FAIL"
    [ "$G_HELD" -gt 0 ] && msg="$msg | held tasks: re-run this command later (or raise the cap)"
    [ -n "$G_STOP" ] && msg="$msg | stopped early ($G_STOP): re-run this command later; finished and running tasks are skipped"
    echo "$msg"
}
script_var() {  # <script> <var>: value of the first `var=value` line (quotes stripped)
    sed -n "s/^$2=[\"']\{0,1\}\([^\"' ]*\).*/\1/p" "$1" 2>/dev/null | tr -d '\r' | head -1
}
task_of() {  # <per-task script> <STUDY> <TASK_MODE>: the script's TASK string, empty if its TASK= line is not known
    local s=$1 study=$2 tmode=$3 line dt dst mt
    line=$(grep -m1 '^TASK=' "$s" 2>/dev/null | tr -d '\r')
    dt=$(script_var "$s" data_type); dst=$(script_var "$s" dataset_type); mt=$(script_var "$s" model_tag)
    case "$line" in
        'TASK=UFcohort_${STUDY}_${data_type}_${dataset_type}_subtr${SUBSETNUM}_${TASK_MODE}${ADDCMD}/')
            echo "UFcohort_${study}_${dt}_${dst}_subtr${SUBSETNUM}_${tmode}${ADDCMD}/" ;;
        'TASK=UFcohort_${STUDY}_${data_type}_${model_tag}_subtr${SUBSETNUM}_${TASK_MODE}${ADDCMD}/')
            echo "UFcohort_${study}_${dt}_${mt}_subtr${SUBSETNUM}_${tmode}${ADDCMD}/" ;;
        'TASK=UFcohort_${STUDY}_${data_type}_${dataset_type}_${model_tag}_subtr${SUBSETNUM}_${TASK_MODE}${ADDCMD}/')
            echo "UFcohort_${study}_${dt}_${dst}_${mt}_subtr${SUBSETNUM}_${tmode}${ADDCMD}/" ;;
    esac
}
SUBTAG=""; [ "$SUBSETNUM" != "0" ] && SUBTAG="_sub${SUBSETNUM}"

for i in "${!DATASETS[@]}"
do
    DATASET="${DATASETS[$i]}"
    NUM_CLASS="${CLASSES[$i]}"
    TASK_MODE="${TASK_MODES[$i]}"
    RUN_SCRIPT="$SCRIPT"
    if [ "$DATASET" = "Diabetes_all_split" ]; then RUN_SCRIPT="$DIABETES_SCRIPT"; fi
    JOB="uf${JT}_${DATASET%_all_split}${LPTAG}${SUBTAG}"
    # wandb run name = TASK with "." removed and "/" -> "_", + "_%Y%m%d_%H%M%S" (main_finetune_downstream_UFcohort*.py)
    TASK=$(task_of "$RUN_SCRIPT" "$DATASET" "$TASK_MODE")
    FILTER=()
    if [ -n "$TASK" ]; then
        WNAME=${TASK//./}; WNAME=${WNAME//\//_}
        FILTER=(--wandb-project OCTCubeM --wandb-metric test_auc_roc --wandb-regex "^$(rx_escape "$WNAME")_[0-9]{8}_[0-9]{6}\$")
    else
        echo "WARNING: unknown TASK= template in $RUN_SCRIPT: wandb check disabled for $DATASET (SLURM job-name check only)" >&2
    fi
    # ADDCMD is intentionally unquoted (empty -> vanishes; it is the last positional argument of the per-task scripts)
    guard submit "${FILTER[@]}" -- sbatch --job-name=$JOB "${SB_EXTRA[@]}" $RUN_SCRIPT $DATASET $MODEL $NUM_CLASS $Eval_score $TASK_MODE $SUBSETNUM $ADDCMD
    rc=$?
    guard_count $rc || break
done
guard_summary
