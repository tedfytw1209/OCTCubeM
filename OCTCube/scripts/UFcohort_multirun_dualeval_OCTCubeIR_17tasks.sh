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

# Late-fusion ("easy" dual eval) of the OCT-only and IR-only OCTCube-IR single-tower runs, all 17 tasks.
# 17-task counterpart of UFcohort_multirun_dualeval_OCTCubeIR.sh / _systask_OCTCubeIR.sh (whose DATASETS lists are the
# filtered tasks / PD,DKD,Diabetes). Submits one finetune_UFcohort_IRB2024v5_dualeval_OCTCubeIR.sh job per task whose
# two checkpoint-best.pth exist; the others are skipped with a message so it can be re-run as runs finish.
# Run with `bash` from the repo root (login node).
#
# Positional: [SCRIPT] [Eval_score] [SUBSETNUM] [ADDCMD] [group: all|main|add|sys]
# ADDCMD must equal the ADDCMD of the single-tower runs (use --freeze_extractor for linear probing). The checkpoints read are
#   <CKPT_ROOT>/UFcohort_<STUDY>_IRB2024_v5_3D_st_flash_attn_nodrop_OCTCubeIR_subtr<N>_<TASK_MODE><ADDCMD>/checkpoint-best.pth   (OCT-only run)
#   <CKPT_ROOT>/UFcohort_<STUDY>_IRB2024_v5_2D_flash_attn_OCTCubeIR_subtr<N>_<TASK_MODE><ADDCMD>/checkpoint-best.pth            (IR-only run)
# and the eval output dir is  .../UFcohort_<STUDY>_IRB2024_v5_OCTCubeIR_subtr<N>_<TASK_MODE><ADDCMD>EVAL/
#
#bash scripts/UFcohort_multirun_dualeval_OCTCubeIR_17tasks.sh scripts/finetune_UFcohort_IRB2024v5_dualeval_OCTCubeIR.sh AUC 0 --freeze_extractor
#
# Every sbatch goes through scripts/slurm_guard.py, so the command can simply be re-run: a task whose job
# (ufdual[_lp]_<task>) is queued/running, whose wandb eval run (project OCTCubeM, name = the eval OUTPUT_DIR with "."
# removed and "/" -> "_", + "_<YYYYmmdd_HHMMSS>") is running, or which finished with test_auc_roc is skipped.
# A task over a GUARD_MAX_* cap you set (none by default) is held and reported. Environment:
#   DRY_RUN=1 (print only; all checks are still made)  CKPT_ROOT=<dir> (where the single-tower runs are, default below)
#   GUARD=0 (plain sbatch)  GUARD_FORCE=1 (resubmit anyway)  GUARD_WANDB=0  GUARD_LIMIT=0  GUARD_ON_LIMIT=hold|wait
#   GUARD_MAX_GPUS/CPUS/MEM/JOBS/SUBMIT (caps you set; none = no limit)  GUARD_PYTHON (default python3)  GUARD_WANDB_PYTHON (python with wandb)

SCRIPT=${1:-"scripts/finetune_UFcohort_IRB2024v5_dualeval_OCTCubeIR.sh"}
Eval_score=${2:-"AUC"}
SUBSETNUM=${3:-0}
ADDCMD=${4:-""}
GROUP=${5:-"all"}
if [ "$ADDCMD" = "-" ]; then ADDCMD=""; fi
export DRY_RUN=${DRY_RUN:-0}

data_type="IRB2024_v5"
CKPT_ROOT=${CKPT_ROOT:-/orange/ruogu.fang/tienyuchang/OCTCube_results/outputs_ft_st}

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
    *) echo "ERROR: group must be all|main|add|sys (got '$GROUP')" >&2; exit 1 ;;
esac

LPTAG=""
case "$ADDCMD" in *freeze_extractor*) LPTAG="_lp" ;; esac

# ---- submission guard (scripts/slurm_guard.py) -----------------------------------------------------------------------
GUARD_PY=${GUARD_PY:-"$(dirname "$0")/slurm_guard.py"}
guard() { "${GUARD_PYTHON:-python3}" "$GUARD_PY" "$@"; }
export GUARD_RUN_ID="run$$-$(date +%s)"   # one id per launcher run: GUARD_MAX_SUBMIT and DRY_RUN totals count this run only
rx_escape() { printf '%s' "$1" | sed 's/[][\.*^$+?(){}|]/\\&/g'; }
G_SUB=0; G_FIN=0; G_RUN=0; G_HELD=0; G_FAIL=0; G_STOP=""; N_NOCKPT=0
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
    local msg="SUMMARY: $verb $G_SUB | skipped finished $G_FIN | skipped running/queued $G_RUN | held by cap $G_HELD | checkpoints missing $N_NOCKPT"
    [ "$G_FAIL" -gt 0 ] && msg="$msg | failed $G_FAIL"
    [ "$G_HELD" -gt 0 ] && msg="$msg | held tasks: re-run this command later (or raise the cap)"
    [ -n "$G_STOP" ] && msg="$msg | stopped early ($G_STOP)"
    [ -n "$G_STOP" ] || [ "$N_NOCKPT" -gt 0 ] && msg="$msg | re-run this command later; finished and running tasks are skipped"
    echo "$msg"
}
# wandb name of the eval = --task ${OUTPUT_DIR} of the per-task script, "." removed, "/" -> "_", + "_%Y%m%d_%H%M%S"
EVAL_OUT_TEMPLATE='OUTPUT_DIR=/orange/ruogu.fang/tienyuchang/OCTCube_results/outputs_ft_st/UFcohort_${STUDY}_${data_type}_${model_tag}_subtr${SUBSETNUM}_${TASK_MODE}${ADDCMD}/'
WANDB_OK=1
if ! grep -qF -- "$EVAL_OUT_TEMPLATE" "$SCRIPT" 2>/dev/null || ! grep -q '^model_tag="OCTCubeIR"' "$SCRIPT" \
   || ! grep -q '^ADDCMD="${ADDCMD}EVAL"' "$SCRIPT" || ! grep -qF -- '--task ${OUTPUT_DIR}' "$SCRIPT"; then
    echo "WARNING: $SCRIPT does not have the expected OUTPUT_DIR / --task template: wandb check disabled (SLURM job-name check only)" >&2
    WANDB_OK=0
fi

for i in "${!DATASETS[@]}"
do
    DATASET="${DATASETS[$i]}"
    NUM_CLASS="${CLASSES[$i]}"
    TASK_MODE="${TASK_MODES[$i]}"

    OCT_CKPT=${CKPT_ROOT}/UFcohort_${DATASET}_${data_type}_3D_st_flash_attn_nodrop_OCTCubeIR_subtr${SUBSETNUM}_${TASK_MODE}${ADDCMD}/checkpoint-best.pth
    FUNDUS_CKPT=${CKPT_ROOT}/UFcohort_${DATASET}_${data_type}_2D_flash_attn_OCTCubeIR_subtr${SUBSETNUM}_${TASK_MODE}${ADDCMD}/checkpoint-best.pth

    if [[ ! -f "$OCT_CKPT" ]] || [[ ! -f "$FUNDUS_CKPT" ]]; then
        echo "=== Skipping $DATASET: checkpoint(s) not found yet ==="
        [[ -f "$OCT_CKPT" ]]    || echo "  missing OCT checkpoint:    $OCT_CKPT"
        [[ -f "$FUNDUS_CKPT" ]] || echo "  missing FUNDUS checkpoint: $FUNDUS_CKPT"
        N_NOCKPT=$((N_NOCKPT + 1))
        continue
    fi

    FILTER=()
    if [ "$WANDB_OK" = "1" ]; then
        EVAL_OUT="/orange/ruogu.fang/tienyuchang/OCTCube_results/outputs_ft_st/UFcohort_${DATASET}_${data_type}_OCTCubeIR_subtr${SUBSETNUM}_${TASK_MODE}${ADDCMD}EVAL/"
        WNAME=${EVAL_OUT//./}; WNAME=${WNAME//\//_}
        FILTER=(--wandb-project OCTCubeM --wandb-metric test_auc_roc --wandb-regex "^$(rx_escape "$WNAME")_[0-9]{8}_[0-9]{6}\$")
    fi
    # "$ADDCMD" is quoted so an empty ADDCMD still occupies positional arg 8
    guard submit "${FILTER[@]}" -- sbatch --job-name=ufdual${LPTAG}_${DATASET%_all_split} $SCRIPT $DATASET $OCT_CKPT $FUNDUS_CKPT $NUM_CLASS $Eval_score $TASK_MODE $SUBSETNUM "$ADDCMD" --wandb_tags late_fusion
    rc=$?
    guard_count $rc || break
done
guard_summary
