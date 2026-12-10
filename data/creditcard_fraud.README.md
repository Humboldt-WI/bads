# Credit-card fraud teaching extract

`creditcard_fraud.csv.gz` supports the [classification case](../excercise-cases/4_classification/fraud_detection.ipynb). Students use this compressed file directly with pandas; no Kaggle account or full-source download is needed.

## Source and attribution

Credit Card Fraud Detection, collected through a collaboration between **Worldline and the Machine Learning Group at Université Libre de Bruxelles (ULB)**. Authors: **Andrea Dal Pozzolo, Olivier Caelen, and Gianluca Bontempi**.

- Original publication: Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson, and Gianluca Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification*. IEEE Symposium on Computational Intelligence and Data Mining, 2015.
- Original dataset: <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>
- Downloaded mirror: [OpenML dataset 1597, version 1](https://www.openml.org/search?type=data&id=1597).
- Exact source file: <https://www.openml.org/data/v1/download/1673544/creditcard.arff>
- Original ARFF MD5, as recorded by OpenML: `178bcf9bb1f31a3dfe12d0e577884add`.
- Source and licensing metadata checked on 10 December 2026. OpenML's generic license field says “Public”; the original owner's [Kaggle metadata](https://www.kaggle.com/api/v1/datasets/view/mlg-ulb/creditcardfraud) identifies “Database: Open Database, Contents: Database Contents”. The original source terms are retained below.

## License notice

This adapted database, `creditcard_fraud.csv.gz`, is made available under the **Open Data Commons Open Database License (ODbL) v1.0**: <https://opendatacommons.org/licenses/odbl/1-0/>. Rights in individual contents are licensed under the **Database Contents License (DbCL) v1.0**: <https://opendatacommons.org/licenses/dbcl/1-0/>. Retain the source attribution, this notice, and the description of changes when redistributing the extract. These data licenses apply to the dataset; they do not assign a license to unrelated course code or materials.

## Changes for the teaching case

The original contains 284,807 transactions, including 492 frauds (about 0.172%), from two days in September 2013. The extract is genuine sampled source data, not synthetic data.

1. Retain the first row for each distinct vector of the 29 model inputs (`V1`–`V28`, `Amount`). Exclude both `Time` and `Class` from this duplicate key. This leaves 275,663 rows: 275,190 legitimate and 473 fraudulent. Removing duplicate model inputs before sampling avoids identical vectors occurring in different partitions. Labels and model scores do not determine which duplicate to retain.
2. Independently sample 39,800 legitimate and 200 fraudulent rows without replacement, using pandas `sample(random_state=67)` for each class. Shuffle the concatenated sample with the same seed.
3. Keep all source columns, serialize numerical values to six decimal places, and gzip the CSV with `mtime=0`. There are no missing values. Recheck that rounding has not introduced duplicate predictor vectors.
4. The notebook drops `Time` and separates `Class` into `y`; `X` contains the other 29 columns. Scaling is learned inside each model's training pipeline, never during extract creation or whole-file loading.

The resulting file has **40,000 rows, 200 frauds (0.50%), 31 columns, and 4,775,246 bytes**. Its SHA-256 is `4c8d3716b46ce29d24e169af9f882f5a1722b60627f6cb50aeb9accda41f756a`.

Fraud prevalence has been increased relative to the source. Precision, average precision, probability calibration, and alert counts are specific to this sample and cannot be interpreted as estimates for the original population or live payment traffic. The notebook's stratified 60/20/20 split yields 120/40/40 frauds in training/validation/test. A future deployment assessment requires time-aware data and leakage checks appropriate to the business.

## Data dictionary

| Columns | Description |
|---|---|
| `Time` | Seconds elapsed since the first source transaction; retained for provenance, excluded from modeling |
| `V1`–`V28` | Publisher's numerical PCA components; original meanings withheld for confidentiality |
| `Amount` | Transaction amount in the source dataset |
| `Class` | 1 = fraudulent; 0 = legitimate |

## Reproduce the extract (instructors only)

Download the exact ARFF linked above, then run from the repository root:

```bash
python excercise-cases/4_classification/prepare_data.py /path/to/creditcard.arff
```

The script requires pandas and NumPy, verifies the source checksum, and writes the bundled extract. It was checked with pandas 3.1.1 and NumPy 2.5.4. Different serialization or gzip implementations may change compressed bytes; the loader deliberately verifies the distributed file's checksum. Students should use the bundled file, not recreate it. The notebook searches local folders first, then downloads the same small file from the course GitHub repository and caches it locally when possible.
