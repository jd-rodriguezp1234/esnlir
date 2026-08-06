# ESNLIR

**A Spanish multi-genre NLI dataset with explicit causal annotation**, plus the full pipeline that
builds it — corpus extraction, pair mining from discourse connectors, split generation, stress-test
construction, and baseline training.

> **ESNLIR: Expanding Spanish NLI Benchmarks with Multi-Genre and Causal Annotation**
> Johan R. Portela, Nicolás Pérez-Terán, Rubén Manrique — Universidad de los Andes, Bogotá
> *Applied Informatics*, Springer, 2026, pp. 345–361
> [doi:10.1007/978-3-032-07175-0_23](https://doi.org/10.1007/978-3-032-07175-0_23)

Spanish NLI resources are small and genre-poor, and — like their English counterparts — they
collapse every relationship into entailment / contradiction / neutral. ESNLIR adds a fourth class,
**`reasoning`**, for cause–effect pairs, and draws from **34 corpora across 8 genres** so that
generalization across text types can actually be measured.

| | |
|---|---|
| 🤗 Dataset | [`Flaglab/ESNLIR-dataset`](https://huggingface.co/datasets/Flaglab/ESNLIR-dataset) |
| 📦 Archive | [Zenodo record 15002575](https://zenodo.org/records/15002575) |
| 📄 Paper | [doi:10.1007/978-3-032-07175-0_23](https://doi.org/10.1007/978-3-032-07175-0_23) |

## The dataset

Four labels — `contrasting`, `entailment`, `neutral`, `reasoning` — assigned from the discourse
connector linking two sentences, except `neutral`, which is built by pairing sentences from
different paragraphs. Every split is **class-balanced by construction**.

| split | file | pairs |
|---|---|---|
| train | `train.json` | 4,387,968 |
| validation | `val.json` | 67,400 |
| test | `test.json` | 80,216 |

Genres: `articles` (web and encyclopedia), `books` (public-domain and open-access literature),
`comments` (social networks), `legal` (Colombian legal documents), `clinical` (open case reports),
`news`, `talks` (mostly TED), `theses` (Universidad de los Andes).

Splits are **doubly stratified**: articles are partitioned first, so no source article appears in
two splits and no sentence pair leaks across them; then each split is downsampled to class balance.
Several corpora are held out to the test split only, to measure out-of-domain generalization —
`esbooks__eswikibooks`, `esbooks__libreriaunal`, `escomments__reddit`, `escomments__suicide`,
`eslegal__entrevistas_comision_verdad`, `esmedical__BVS`, `esmedical__SPACC`, `esmedical__TEI_ES`,
`esnews__eswikinews`, `estalks__TED`.

### Stress tests

Four adversarial variants of the test set, following [Naik et al. (2018)](https://aclanthology.org/C18-1198/),
each 80,216 pairs, each applying a transformation that **should not change the label**:

| file | transformation |
|---|---|
| `test_length_mismatch.json` | premise padded with *"y verdadero es verdadero…"* repeated |
| `test_negation.json` | *"y falso no es verdadero"* appended to the hypothesis |
| `test_overlap.json` | *"y verdadero es verdadero"* appended, to force lexical overlap |
| `test_spelling.json` | a word in the premise is misspelled |

### Human-validated subset

`full_labeled_final_dataset.json` (2,136 pairs) is a random sample annotated by **27 Spanish-speaking
university students** via LabelStudio, several labels per pair. `labeled_final_dataset.json` keeps
only pairs whose human majority label matched the connector-derived one.

Fewer than half survive that filter — the headline caveat of this dataset. Where the connector label
and human judgement disagree, one of three things went wrong: the annotator lacked domain knowledge,
the instructions were unclear, or the connector was misapplied when the pair was mined.

## Baseline results

XLM-RoBERTa is the strongest baseline; BERT-based models roughly double the XGBoost baseline.

| model | accuracy | macro F1 |
|---|---|---|
| Majority class | 0.250 | 0.250 |
| XGBoost | 0.350 | 0.348 |
| BERTIN | 0.663 | 0.664 |
| **XLM-RoBERTa** | **0.676** | **0.676** |

Per-class accuracy:

| model | contrasting | entailment | neutral | reasoning |
|---|---|---|---|---|
| XGBoost | 0.345 | 0.436 | 0.278 | 0.341 |
| BERTIN | 0.683 | 0.626 | 0.669 | 0.675 |
| XLM-RoBERTa | 0.664 | 0.676 | **0.695** | 0.667 |

`neutral` is the easiest class for every BERT-based model — but note it is also the one built
differently (paragraph pairing rather than connectors), which introduces a bias in its favour.

### Stress-test results (XLM-RoBERTa, per-class accuracy)

| test | contrasting | entailment | neutral | reasoning |
|---|---|---|---|---|
| `test` (baseline) | 0.664 | 0.676 | 0.695 | 0.667 |
| `test_length_mismatch` | **0.513** | **0.524** | 0.755 | 0.654 |
| `test_negation` | **0.580** | **0.575** | 0.744 | 0.656 |
| `test_overlap` | 0.624 | 0.637 | 0.719 | 0.665 |
| `test_spelling` | 0.687 | 0.646 | 0.677 | 0.659 |

Misspellings barely matter. **Length mismatch and negation cost `contrasting` and `entailment`
15 points each**, while `neutral` and `reasoning` are untouched — so the model is leaning on
sentence length and on negation cues to separate exactly the two classes it should be separating
semantically.

### Human validation

Scoring XLM-RoBERTa on the validated subset instead of the raw test set:

| | accuracy | macro F1 |
|---|---|---|
| original test | 0.676 | 0.676 |
| human-validated | **0.690** | **0.680** |

The per-genre movement is more informative than the aggregate. `comments` goes from second-worst to
second-best (0.647 → 0.719), while `legal` **drops** six points (0.727 → 0.667). Informal text is
easier for lay annotators to label correctly; formal legal text needs domain expertise, so
validation there removed good labels rather than bad ones. Reliable validation of this corpus needs
domain-expert annotators.

## Pipeline

Four stages, each a `run.py` driven by a JSON config in `params/` and writing to `logs/`:

```
auto_nli/extraction/        raw corpora -> sentence pairs labelled by discourse connector
auto_nli/train_test_split/  per-corpus train/val/test split (double stratification)
auto_nli/split_merge/       merge all per-corpus splits into one balanced dataset
auto_nli/model/             baseline (XGBoost) and BERT-based training/evaluation
```

Notebooks cover the parts that are exploratory rather than batch:

| notebook | purpose |
|---|---|
| `0_preprocessing` | getting raw corpora into the Wikipedia-dump XML shape the extractor expects |
| `1_dataset` | dataset inspection and statistics |
| `2_train_test_split` | `dataset_stats/split_count.ipynb` → `dataset_stats.csv`, the corpus list |
| `3_stress_test` | `stress_test_generator.ipynb` builds the four stress sets |
| `4_split_merge` | merge checks |
| `5_model_train` | training analysis |
| `6_label_agreement` | inter-annotator agreement on the human-validated sample |
| `7_paper_coling` | tables and figures for the paper |

## Installation

Requires **Python 3.11**, **Poetry**, and CUDA 12.4 for the GPU stages ([CUDA install
guide](https://www.cherryservers.com/blog/install-cuda-ubuntu)).

```bash
poetry install
poetry shell
```

## Running the pipeline

All commands are run from the repository root. Each stage reads every config in its `params/`
directory, so run them as a loop rather than one line per corpus.

**1. Extract pairs** — from XML in Wikipedia-dump format (see `notebooks/0_preprocessing`):

```bash
mkdir -p logs/extraction
for cfg in params/extraction/*.json; do
  name=$(basename "$cfg" .json)
  python -W ignore auto_nli/extraction/run.py --config-file "$cfg" >& "logs/extraction/$name.log"
done
```

**2. Split each corpus** into train/val/test:

```bash
mkdir -p logs/train_test_split
for cfg in params/train_test_split/*.json; do
  name=$(basename "$cfg" .json)
  python -W ignore auto_nli/train_test_split/run.py --config-file "$cfg" >& "logs/train_test_split/$name.log"
done
```

**3. Merge into the final dataset.** First run `notebooks/2_train_test_split/dataset_stats/split_count.ipynb`
to produce `dataset_stats.csv`, then add an `only_test` column (`TRUE` for corpora held out to the
test split, `FALSE` otherwise):

```bash
python -W ignore auto_nli/split_merge/run.py \
  --config-file params/split_merge/base_dataset.json >& logs/split_merge/base_dataset.log
```

**4. Build the stress tests** with `notebooks/3_stress_test/stress_test_generator.ipynb`.

**5. Train and evaluate.** XGBoost baseline:

```bash
python -W ignore auto_nli/model/baseline/run.py \
  --config-file params/model/baseline.json >& logs/model/baseline.log
```

BERT-based models (`roberta`, `xlmroberta`, and `_annot` variants trained on the annotated subset):

```bash
for m in roberta roberta_annot xlmroberta xlmroberta_annot; do
  python -W ignore auto_nli/model/bert_based/run.py \
    --config-file "params/model/$m.json" >& "logs/model/$m.log"
done
```

> These were run on a university server with a specific GPU pinned at line 3 of
> `auto_nli/model/bert_based/run.py`. Comment that line out to use every available GPU.

## Repository layout

```
auto_nli/          pipeline stages (extraction, train_test_split, split_merge, model)
params/            one JSON config per corpus per stage; edit these, not the code
logs/              stage output, one log per corpus
notebooks/         preprocessing, statistics, stress tests, agreement, paper tables
connectors.json    the discourse connectors that define each class
extract.py         standalone extraction helper
```

## Downstream work

ESNLIR is used to evaluate prompted LLMs against these fine-tuned baselines in
[`Pacolas/NLI-via-LLM`](https://github.com/Pacolas/NLI-via-LLM). The finding there is that no
prompted 7–8B model comes within 25 points of the XLM-RoBERTa baseline reported above.

## Citation

```bibtex
@InProceedings{portela2025esnlirspanishmultigenredataset,
  author    = {Portela, Johan R. and P{\'e}rez-Ter{\'a}n, Nicol{\'a}s and Manrique, Rub{\'e}n},
  editor    = {Florez, Hector and Peluffo-Ordo{\~{n}}ez, Diego},
  title     = {{ESNLIR}: Expanding Spanish {NLI} Benchmarks with Multi-genre and Causal Annotation},
  booktitle = {Applied Informatics},
  year      = {2026},
  publisher = {Springer Nature Switzerland},
  address   = {Cham},
  pages     = {345--361},
  isbn      = {978-3-032-07175-0},
  doi       = {10.1007/978-3-032-07175-0_23},
}
```
