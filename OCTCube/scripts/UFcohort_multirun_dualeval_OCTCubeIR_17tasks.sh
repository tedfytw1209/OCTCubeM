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

SCRIPT=${1:-"scripts/finetune_UFcohort_IRB2024v5_dualeval_OCTCubeIR.sh"}
Eval_score=${2:-"AUC"}
SUBSETNUM=${3:-0}
ADDCMD=${4:-""}
GROUP=${5:-"all"}
if [ "$ADDCMD" = "-" ]; then ADDCMD=""; fi

data_type="IRB2024_v5"
CKPT_ROOT=/orange/ruogu.fang/tienyuchang/OCTCube_results/outputs_ft_st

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
        continue
    fi

    echo "sbatch --job-name=ufdual${LPTAG}_${DATASET%_all_split} $SCRIPT $DATASET $OCT_CKPT $FUNDUS_CKPT $NUM_CLASS $Eval_score $TASK_MODE $SUBSETNUM $ADDCMD --wandb_tags late_fusion"
    # "$ADDCMD" is quoted so an empty ADDCMD still occupies positional arg 8
    sbatch --job-name=ufdual${LPTAG}_${DATASET%_all_split} $SCRIPT $DATASET $OCT_CKPT $FUNDUS_CKPT $NUM_CLASS $Eval_score $TASK_MODE $SUBSETNUM "$ADDCMD" --wandb_tags late_fusion
done
