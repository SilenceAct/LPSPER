# LPSPER

MATLAB reference implementation of **Low-rank Preserved Selective
Projection with Embedding Regression (LPSPER)** for hyperspectral image
dimensionality reduction.

LPSPER integrates low-rank representation, projection learning, robust
embedding regression, and row-sparse feature selection in one model.

## Paper

Y.-J. Deng, T. Zhang, L. Ren, H.-C. Li, and Q. Du, "Feature Selective
Projection Learning via Low-Rank Embedding Regression for Feature
Dimensionality Reduction of Hyperspectral Images," *IEEE Sensors Journal*,
vol. 25, no. 21, pp. 40020-40035, 2025.

https://doi.org/10.1109/JSEN.2025.3612145

Please cite the paper and this repository when using the code.

## Repository structure

```text
LPSPER/
|-- demo_LPSPER_Salinas.m
|-- src/
|   |-- lpsper.m
|   |-- solve_low_rank_representation.m
|   |-- transform_lpsper.m
|   |-- average_filter_cube.m
|   |-- extract_labeled_pixels.m
|   |-- reference_normalize.m
|   |-- stratified_split.m
|   |-- one_nn_predict.m
|   `-- classification_metrics.m
|-- tests/
|   `-- run_tests.m
`-- data/
    `-- README.md
```

## Requirements

- MATLAB R2021a or later
- No additional MATLAB toolboxes are required

The low-rank representation step uses an `nTrain`-by-`nTrain` coefficient
matrix and therefore has cubic time complexity in the number of training
samples.

## Quick start

1. Place `Salinas_corrected.mat` and `Salinas_gt.mat` in `data/`.
2. From MATLAB, run:

```matlab
results = demo_LPSPER_Salinas;
```

The demo uses 1% training samples, 30 retained dimensions, 1-NN
classification, and ten reproducible class-stratified trials.

## Parameter configurations

The supplied experimental code and the published article contain different
Salinas parameter settings:

| Configuration | lambda1 | lambda2 | lambda3 |
|---|---:|---:|---:|
| `reference` (default) | `1e-4` | `1e-4` | `1e-1` |
| `paper` (Section IV-B) | `5e-3` | `5e-4` | `5e-2` |

The default preserves the behavior of the supplied implementation and is
the configuration used for code-level reproduction:

```matlab
results = demo_LPSPER_Salinas([], "reference");
```

To evaluate the values reported in the article:

```matlab
results = demo_LPSPER_Salinas([], "paper");
```

This distinction is intentional and avoids silently presenting one
configuration as the other.

### Why the parameter settings differ

The most likely explanation is that the parameter search reported in the
article and the released experimental code correspond to different stages
of the implementation. The available scripts contain variations in spatial
filter size, normalization, random data splits, and optimization details.
Because the three regularization terms are sensitive to the numerical scale
of the input data and intermediate variables, these implementation changes
can substantially alter the effective parameter ranges.

In particular, the parameter values reported in Section IV-B do not
reproduce Table I when directly applied to the supplied solver, whereas the
values embedded in the reference demo produce results close to the published
OA. Differences between random train/test splits may explain small numerical
variations, but they do not explain the full performance gap observed here.

The repository therefore uses the implementation-associated `reference`
configuration by default for reproducibility and retains the published
`paper` configuration as an explicit comparison option. This explanation is
based on the available code and experimental evidence; the original
parameter-search records would be required to identify the exact historical
cause.

### Validation results

Using ten fixed class-stratified splits, this cleaned implementation produced:

| Configuration | OA | AA | Kappa |
|---|---:|---:|---:|
| `reference` | `94.81 +/- 0.27%` | `97.06 +/- 0.46%` | `94.23 +/- 0.30%` |
| `paper` | `52.68 +/- 0.77%` | `46.72 +/- 1.28%` | `47.31 +/- 0.85%` |

The article reports `94.24 +/- 0.60%` OA, `95.85 +/- 0.43%` AA, and
`93.59 +/- 0.67%` kappa. Thus, the supplied solver reproduces the reported
OA only with its reference-code parameter values; the parameter values
listed in Section IV-B are retained as an explicit comparison mode but do
not reproduce Table I when directly applied to the supplied solver.

## Core API

```matlab
options = struct( ...
    "NumDimensions", 30, ...
    "Lambda1", 1e-4, ...
    "Lambda2", 1e-4, ...
    "Lambda3", 1e-1, ...
    "MaxIterations", 10);

model = lpsper(XTrain, yTrain, options);
ZTrain = transform_lpsper(model, XTrain);
ZTest = transform_lpsper(model, XTest);
```

`XTrain` contains samples in rows. The learned projection is available as
`model.Projection`, while `model.Objective` contains the outer-iteration
objective values.

## Reproducibility notes

- The Salinas cube is spatially averaged with a 5-by-5 zero-padded filter,
  matching the supplied demo.
- Normalization follows the supplied code: each sample is z-scored across
  bands, then each band is scaled to `[0, 1]` over all labeled pixels.
- Random splits use fixed trial seeds rather than committed `.mat` index
  files.
- The objective now evaluates the nuclear norm of `Z`; the supplied code
  used `trace(Z)` only for reporting the objective.
- Dataset files and generated results are excluded from version control.

## Tests

```matlab
addpath("tests");
run_tests;
```

## Questions and feedback

For questions about the method, implementation, or experimental
reproduction, contact Tao Zhang at
[lookaround.zhang@foxmail.com](mailto:lookaround.zhang@foxmail.com).

Bug reports, reproduction discrepancies, and suggestions for improvement
are welcome through GitHub Issues or email.

## License

This project is released under the MIT License. See `LICENSE`.
