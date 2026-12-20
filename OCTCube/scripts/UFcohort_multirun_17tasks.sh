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
#   DRY_RUN=1                           print the sbatch lines only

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

for i in "${!DATASETS[@]}"
do
    DATASET="${DATASETS[$i]}"
    NUM_CLASS="${CLASSES[$i]}"
    TASK_MODE="${TASK_MODES[$i]}"
    RUN_SCRIPT="$SCRIPT"
    if [ "$DATASET" = "Diabetes_all_split" ]; then RUN_SCRIPT="$DIABETES_SCRIPT"; fi
    JOB="uf${JT}_${DATASET%_all_split}${LPTAG}"
    # ADDCMD is intentionally unquoted (empty -> vanishes; it is the last positional argument of the per-task scripts)
    echo "sbatch --job-name=$JOB ${SB_EXTRA[*]} $RUN_SCRIPT $DATASET $MODEL $NUM_CLASS $Eval_score $TASK_MODE $SUBSETNUM $ADDCMD"
    if [ "${DRY_RUN:-0}" != "1" ]; then
        sbatch --job-name=$JOB "${SB_EXTRA[@]}" $RUN_SCRIPT $DATASET $MODEL $NUM_CLASS $Eval_score $TASK_MODE $SUBSETNUM $ADDCMD
    fi
done
