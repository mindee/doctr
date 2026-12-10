# Table structure recognition

Table structure models parse the image of a table into a machine-understandable grid: they localize every cell
(spatial structure) and recover the rows and columns it spans (logical structure).

## Architectures

| Architecture | Paper |
| --- | --- |
| {func}`~doctr.models.table_structure.tablecenternet` {bdg-secondary}`default` | [TableCenterNet: A one-stage network for table structure recognition](https://arxiv.org/abs/2504.17522) |
| {func}`~doctr.models.table_structure.lynxtsr` | [LynxTSR: An 11.9M-Parameter Table Structure Recognizer That Holds Up Away From Its Training Data](https://github.com/torvexlabs/lynxtsr) |

## Benchmark

| Architecture | Input shape | # params | Recall | Precision | F1 | Structure acc. | TEDS-S | sec/it (batch 1) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tablecenternet` | (1024, 1024, 3) | 7.1 M | 96.53 | 96.61 | 96.57 | 78.80 | 94.95 | 0.95 |
| `lynxtsr` | (640, 640, 3) | 11.8 M | 73.46 | 78.75 | 76.01 | 73.10 | 86.80 | 0.19 |

The metrics are produced by `references/table/evaluate.py` with
{class}`~doctr.utils.metrics.TableCellMetric`: cell detection **recall**, **precision** and **F1** (cells matched
above an IoU of 0.5), **structure accuracy**, the share of matched cells whose row and column spans are correct, and
**TEDS-S**, the tree-edit-distance similarity of the table structures (reported when `lynxteds` is installed).
Each model reads its tables as its predictor does: TableCenterNet centred on its canvas, LynxTSR at the top left of
it (`--keep_ratio --symmetric_pad` and `--keep_ratio`).

The benchmark is the validation split of ICDAR 2013, TG24K and WTW (7,793 tables), and both models are trained on
its train split, LynxTSR fine-tuned from the weights of its authors on a 640 x 640 canvas (their weights, on a
488 x 488 canvas, reach an F1 of 64.48 and a TEDS-S of 74.09). By source (F1 / TEDS-S):

| Architecture | ICDAR 2013 (78 tables) | TG24K (4,800 tables) | WTW (2,915 tables) |
| --- | ---: | ---: | ---: |
| `tablecenternet` | 92.51 / 91.84 | 95.36 / 96.59 | 97.64 / 92.34 |
| `lynxtsr` | 76.49 / 94.28 | 92.04 / 96.06 | 62.29 / 71.36 |

LynxTSR is ~5x faster, but much less accurate on WTW (photos of wired tables, often skewed or curved). The times are
those of the table predictors on 100 tables of the benchmark, on a CPU (Intel Core i7-14700K, 8 threads).

## Usage

```python
from doctr.models import ocr_predictor, table_predictor

# In the OCR pipeline: tables are located by the layout model, then parsed
predictor = ocr_predictor(pretrained=True, detect_tables=True)
# with another table structure model
predictor = ocr_predictor(pretrained=True, detect_tables=True, table_arch="lynxtsr")

# On its own, on images of tables
tables = table_predictor("tablecenternet", pretrained=True)
# LynxTSR reads the table at the top left of a 640 x 640 canvas
tables = table_predictor("lynxtsr", pretrained=True)
```

See [](../user_guide/layout_and_tables.md#table-structure-recognition) to work with the recognized tables.
