#!/usr/bin/env bash
source "$(dirname "$0")/run_full_exp.sh" || exit 1
prepare_experiments || exit 1

# 缓存缺失时先用该数据集的 BPRMF 建立缓存，避免两个进程同时写 BaseReader.pkl。
baselines=()
for prefix in Grocery ML1M; do
    dataset=Grocery_and_Gourmet_Food
    [[ $prefix == ML1M ]] && dataset=MovieLens_1M
    if [[ -s ../data/$dataset/BaseReader.pkl ]]; then
        baselines+=("${prefix}_BPRMF")
    else
        run_experiment "${prefix}_BPRMF" || exit 1
    fi
    baselines+=("${prefix}_LightGCN")
done

# 单卡最多同时跑一个 DCCF 和一个基线，各组独立推进。
# 独立进程组便于中断时一并停止训练进程和数据加载进程。
set -m
stop_groups() {
    local pid
    for pid in $(jobs -pr); do
        kill -TERM -- "-$pid" 2>/dev/null
    done
    wait
    exit 130
}
trap stop_groups INT TERM
run_experiment_group {Grocery,ML1M}_{DCCF_Original,DCCF_no_cl} >"$run_dir/dccf.console" 2>&1 &
dccf_pid=$!
run_experiment_group "${baselines[@]}" >"$run_dir/baselines.console" 2>&1 &
baseline_pid=$!

status=0
wait "$dccf_pid" || status=1
wait "$baseline_pid" || status=1
if (( status )); then
    echo "有实验失败，请查看 $run_dir 下的 .console 文件" >&2
else
    echo "全部实验已完成"
fi
exit "$status"
