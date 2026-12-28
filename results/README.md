# Measurements

`summary.csv` holds the latencies from the table in [BENCHMARK.md](../BENCHMARK.md). `scripts/plot_summary.py` draws
the chart in the main README from it.

`accuracy.csv` holds the output of `models/eval_accuracy_imagenette.py` from 26 December 2026, measured on a PC.

The other files are the unedited CSV output of the phone runs from 25 July 2026:

| File | Rows in the table |
|---|---|
| `mobilenetv2_static_batch.csv` | 1, 2 (and one extra run with `--nnapi-fp16`, 419.4 ms) |
| `mobilenetv2_dynamic_int8.csv` | 3, 4 |
| `mobilenetv2_dynamic_batch.csv` | none: model as shipped, NNAPI took 0 of 59 nodes (step 1 in BENCHMARK.md) |

I no longer have the raw files for rows 6 to 11 (static INT8 and SqueezeNet). Those numbers exist only in the table.
