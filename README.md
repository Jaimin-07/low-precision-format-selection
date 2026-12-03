# Data-Dependent Low-Precision Format Selection

A CS611 team project at IIT Kanpur exploring efficient selection of block-scaled numerical formats for matrix multiplication. Instead of evaluating every candidate with a full exponent search, the project compares importance-based, feature-selection, histogram-based and calibration-sampling strategies.

## Problem statement

Given a weight matrix `W` and calibration inputs `X_cal`, select a low-precision format that minimizes the relative Frobenius error between `W @ X_cal` and `Wq @ X_cal`, while reducing selection cost. The supplied experiment evaluates five 4-bit candidates: MXFP E2M1, MXFP E1M2, MXINT4, MXUINT4 and BFP4.

## Key results

On Dataset C, all six notebook variants select **MXFP E2M1**, agreeing with the reference exponent search (12.031% relative output error).

| Method | Reported result |
| --- | --- |
| Block importance | 39.0% of full baseline pass operations |
| Histogram selector | 52.7% of reference-search rounding operations; 12.031% output error |
| Calibration sampling | 13.9% of full baseline pass operations |

These cost measures use different references and are not wall-clock speedups. Results are calibration-only, for one supplied dataset; no held-out test data was supplied.

## Folder contents

```text
Group7_4bit_Dataset-C/
├── README.md
├── W_C.npy, X_cal.npy        data used by all notebooks
├── Algo-1/algo1_block_importance.ipynb
├── Algo-2/algo2_columnwise_k.ipynb
│         algo2_topk_masks.ipynb
│         algo2_generic_feature_union.ipynb
├── Algo-3/algo3_histogram_selector.ipynb
└── Algo-4/algo4_calibration_sampling.ipynb
```

| File | Shape | Role |
| --- | --- | --- |
| `W_C.npy` | (100, 100) float32 | Dataset C weights |
| `X_cal.npy` | (100, 256) float32 | Calibration inputs (not a test set) |

## Requirements

Python 3.9+ with NumPy, pandas, SciPy and Jupyter.

```bash
pip install -r requirements.txt
```

## How to run

Every notebook loads the data from the **parent folder** (`../W_C.npy`, `../X_cal.npy`), so run each one from inside its own `Algo-*` folder. Start from the folder that contains this README.

Run all cells and save the outputs in place (each takes seconds to about a minute):

```bash
cd Algo-1 && jupyter nbconvert --to notebook --execute --inplace algo1_block_importance.ipynb && cd ..
cd Algo-2 && jupyter nbconvert --to notebook --execute --inplace algo2_columnwise_k.ipynb && cd ..
cd Algo-2 && jupyter nbconvert --to notebook --execute --inplace algo2_topk_masks.ipynb && cd ..
cd Algo-2 && jupyter nbconvert --to notebook --execute --inplace algo2_generic_feature_union.ipynb && cd ..
cd Algo-3 && jupyter nbconvert --to notebook --execute --inplace algo3_histogram_selector.ipynb && cd ..
cd Algo-4 && jupyter nbconvert --to notebook --execute --inplace algo4_calibration_sampling.ipynb && cd ..
```

Or interactively: `cd Algo-3`, run `jupyter notebook`, open the notebook and choose *Run All*.

Generated outputs written next to the notebooks (CSV examples are included; generated quantized arrays are not committed): `Algo-4/W_quantized_fast.npy` and `W_quantized_reference.npy`; `Algo-2/generic_vs_bruteforce_comparison.csv` and the `topk_vs_bruteforce_results/` CSVs. If the data files are moved, edit the path cell at the top of each notebook (`W_PATH`/`X_CAL_PATH`; `WEIGHTS_PATH`/`CALIBRATION_PATH` in Algo-4; `WEIGHT_DATASETS["Dataset C"]` in `algo2_generic_feature_union.ipynb`) and re-run that cell before the cells that call `np.load`.

## Shared format conventions (same in every notebook)

All five formats use 4 element bits, row-wise blocks of 32 weights and one shared 8-bit power-of-two exponent per block (exponent range −127 … 127), about 4.32 bits per weight. Rounding is round-to-nearest, ties to even, then saturate. The weights are used as supplied (FP32); nothing is rescaled or shuffled.

| Format | Allowed magnitudes / codes | Baseline exponent |
| --- | --- | --- |
| E2M1 | {0, 0.5, 1, 1.5, 2, 3, 4, 6} × block scale | floor(log2(max\|w\|)) − 2 |
| E1M2 | {0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5} × block scale | shift of −1 from the E2M1 rule |
| MXINT4 | signed codes −8 … 7, step 0.25 × 2^e | floor(log2(max\|w\|)) |
| MXUINT4 | codes 0 … 15, decoded as (q − 8) × 2^e (zero at code 8) | fits the negative extent by 8 and the positive extent by 7 |
| BFP4 | Flexpoint codes −8 … 7 × 2^e | Autoflex: ceil(log2(max\|w\|)) − 3, `BFP_ALPHA = 1` |

MXUINT4 is scored with this midpoint zero point. A plain unsigned format would be ineligible, because `W_C` contains negative weights (49.5 %). Its storage overhead is the same 4 bits per code plus the shared exponent; the zero offset is a fixed constant, so it adds no per-block storage.

Reported error: `100 * ||Y − Wq @ X_cal||_F / ||Y||_F`.

Two references are used for comparison:

- **Full baseline.** Quantize the whole matrix at the baseline exponents and measure the real output error.
- **Brute force / exponent search.** Try exponents in a ±3 window around the baseline for every block, widen to ±5 if the best sits on the window edge, and keep the combination with the smallest real output error.

## Methodology: four algorithm families

| Notebook | Idea | Scores the formats on |
| --- | --- | --- |
| `Algo-1/algo1_block_importance.ipynb` | Score each weight by `W² × calibration-row energy`; rank 32-weight blocks and keep blocks until they carry 50 % (`THRESHOLD = 0.5`) of the importance. Near-ties are refined (`TIE_MODE = "refine"`). | The selected blocks only |
| `Algo-2/algo2_columnwise_k.ipynb` | Keep the 28 weight columns (top 27.5 %) with the largest `sum_r \|W_ri\|`. | `W[:, S] @ X_cal[S, :]` |
| `Algo-2/algo2_topk_masks.ipynb` | Mark the largest 20 % of `\|W\|` and of `\|X_cal\|` entries; keep product terms where either is marked (union mode). | A sparse set of product terms |
| `Algo-2/algo2_generic_feature_union.ipynb` | Take the top 20 % weight columns and top 20 % calibration rows, keep the union of their indices. | `W[:, S] @ X_cal[S, :]` |
| `Algo-3/algo3_histogram_selector.ipynb` | Histogram selector (GHS-2): rank formats from a weighted weight histogram, accept early if the lead is clear, otherwise refine a row sample and the survivors with local exponent moves (±3, including pairs of blocks). The exhaustive search appears only as an evaluation reference and is never called by the selector (a check cell in the notebook verifies this). | Histogram, then sampled rows, then survivors |
| `Algo-4/algo4_calibration_sampling.ipynb` | Quantize every weight, but multiply by only 32 calibration columns: the highest-energy column plus 31 seeded random ones (rescaled). Near-ties are decided on the full calibration set. | Sampled calibration columns |

## Detailed results on Dataset C

- All selectors pick **MXFP E2M1**, matching the exhaustive search.
- Exhaustive-search errors: E2M1 12.031 %, MXINT4 / BFP4 / MXUINT4 13.452 %, E1M2 14.004 %.
- Algorithm 1 uses 39.0 % of the operations of a full baseline pass; Algorithm 4 uses 13.9 %.
- Algorithm 3 reaches 12.031 % (the exhaustive error) with 52.7 % of its roundings (185,264 of 351,800).
- Percentages from sampled scoring in different notebooks are not directly comparable; compare the chosen format and the rank order.

## Notes

- `X_cal` is calibration data; no held-out test set was supplied, so `X_TEST_PATH` / `TEST_PATH` stay unset.
- Do not rescale or shuffle `W_C` or `X_cal`.
- Algo-3 has an optional `RUN_TEST_SUITE` flag (default `False`) that needs extra generator scripts which are not part of this package.

## Contributors

Group 7 — CS611, IIT Kanpur: Naitikkumar H Patel, S Aditya, Jaimin Gajera and Krish Kalgude.

This is collaborative coursework. Individual contributions are not assigned here because they were not verified from the source package. No open-source license is asserted.
