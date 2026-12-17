#!/usr/bin/env bash

# 串行和并行入口共用实验参数与输出规则。
prepare_experiments() {
    cd "$(dirname "${BASH_SOURCE[0]}")/ReChorus/src" || return 1
    python_bin=python
    if ! command -v python >/dev/null; then
        python_bin=../../.venv/bin/python
        [[ -x $python_bin ]] || { echo "找不到 Python 环境" >&2; return 1; }
    fi

    mkdir -p ../log || return 1
    # 原子创建目录，同秒启动时等到下一秒，避免复用已有结果。
    while true; do
        run_dir="../log/full_exp_$(date +%Y%m%d_%H%M%S)"
        mkdir "$run_dir" 2>/dev/null && break
        [[ -d $run_dir ]] || { echo "无法创建 $run_dir" >&2; return 1; }
        sleep 1
    done
    mkdir "$run_dir/weights" || return 1
    echo "实验输出目录 $(realpath "$run_dir")"
}

run_experiment() {
    local name=$1 dataset epochs model
    local -a options=()
    case "$name" in
        Grocery_*) dataset=Grocery_and_Gourmet_Food; epochs=100 ;;
        ML1M_*) dataset=MovieLens_1M; epochs=50 ;;
        *) return 2 ;;
    esac
    case "${name#*_}" in
        DCCF_Original) model=DCCF; options=(--n_layers 2 --n_intents 128 --ssl_reg 0.1 --temp 1.0) ;;
        DCCF_no_cl) model=DCCF; options=(--ablation no_cl --n_layers 2 --n_intents 128) ;;
        BPRMF) model=BPRMF ;;
        LightGCN) model=LightGCN; options=(--n_layers 2) ;;
        *) return 2 ;;
    esac

    echo "开始 $name"
    "$python_bin" main.py --model_name "$model" --dataset "$dataset" --path ../data/ \
        --gpu 0 --emb_size 32 "${options[@]}" --batch_size 4096 --lr 1e-3 \
        --epoch "$epochs" --early_stop 10 --test_all 0 --topk 20,40 --metric NDCG,HR \
        --log_file "$run_dir/$name.txt" --model_path "$run_dir/weights/$name.pt"
}

run_experiment_group() {
    local name status=0
    for name in "$@"; do
        if ! run_experiment "$name"; then
            echo "实验失败 $name" >&2
            status=1
        fi
    done
    return "$status"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    prepare_experiments || exit 1
    run_experiment_group {Grocery,ML1M}_{DCCF_Original,BPRMF,LightGCN,DCCF_no_cl}
fi
