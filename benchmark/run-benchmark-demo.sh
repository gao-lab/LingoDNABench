#!/bin/bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

model_name=nucleotide-transformer-2.5b-multi-species
layer=-1
random_seed=42

if [[ ${1:-} != chromatin ]]; then
    python script/benchmark-default-applications.py "$model_name" ./datasets/promoter/prom_300_tata "$layer" "$random_seed" 1 False
    python script/benchmark-Exon_PSI.py "$model_name" ./datasets/Exon "$layer" "$random_seed" 56 True
    python script/benchmark-exp.py "$model_name" ./datasets/Bulk-RNA-seq "$layer" "$random_seed" 53 True
    python script/benchmark-PPI-PEI.py "$model_name" ./datasets/PPI/tB "$layer" "$random_seed" 1
    python script/variant_effect_prediction-zero-shot.py ./datasets/variant/var_disease_noncoding "$model_name" "$layer"
fi

# The datasets guide explains how to create these TFRecords from the release BEDs.
# These values must match the NT embeddings written to TFRecords.
token_len=$((510 / 6 + 1))
model_dim=2560
for dataset in TFBS DNA_accessibility HM; do
    data_dir="./datasets/$dataset"
    records="$data_dir/$model_name/tfrecords"
    if ! compgen -G "$records/*.tfrecords" >/dev/null; then
        printf 'Missing TFRecords in %s. See datasets/README.md.\n' "$records" >&2
        exit 1
    fi
    mkdir -p "$data_dir/checkpoint" "$data_dir/eval"
    case "$dataset" in
        TFBS) script=TFBS_510-embedding-all_model.py ;;
        DNA_accessibility) script=CA_510-embedding-all_model.py ;;
        HM) script=HM_510-embedding-all_model.py ;;
    esac
    python "script/$script" "$model_name" "$layer" "$token_len" "$model_dim" \
        "$data_dir" "$data_dir/checkpoint" "$data_dir/eval"
done
