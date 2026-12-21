## Getting Started

Install the dependencies and prepare Grocery using the [project README](../../README.md).
Run the native ReChorus entry point from the project root and pass the dataset path.

```bash
python -B ReChorus/src/main.py --model_name BPRMF --emb_size 64 --lr 1e-3 --l2 1e-6 \
    --path ReChorus/data --dataset Grocery_and_Gourmet_Food
```

For other framework tasks, see the [data format](../data/README.md) and [model interface](../src/README.md).
