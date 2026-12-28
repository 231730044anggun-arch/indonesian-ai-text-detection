# Cross-Topic Generalization and Layer Ablation of CNN-BiLSTM for Indonesian AI-Generated Text Detection

This coursework project evaluates Indonesian AI-generated text detectors on a random split and a topic-disjoint split. The [Colab notebook](04_Kode/00_Colab_Environment.ipynb) reproduces the experiments. See the [full test metrics](05_Hasil/final/test_metrics.csv) and the [analysis and limitations](05_Hasil/final/KAJIAN.md).

| Model | Random test macro-F1 | Cross-topic test macro-F1 |
| --- | ---: | ---: |
| TF-IDF + logistic regression | 99.09% | 96.35% |
| CNN | 97.26% | 94.83% |
| BiLSTM | 98.18% | 96.96% |
| CNN-BiLSTM | 95.44% | 96.05% |

BiLSTM had the highest macro-F1 on the cross-topic test set. An exploratory exact McNemar test comparing BiLSTM with logistic regression on that partition yielded p = 0.754.

## Reproduce the data preparation

Use Python 3.11 or newer. Both scripts use only the standard library. Run from the repository root without Python optimization flags.

1. Download [DETECTAI train.csv at the pinned revision](https://huggingface.co/datasets/shouwiku/detectai-indonesian/resolve/7ba07fffc32ec81b0d6e660a1ebfea9ec9400fc0/train.csv) into 03_Dataset/train.csv. Keep its original bytes. The split script verifies SHA-256.
2. Run the following commands.

~~~sh
python 03_Dataset/audit_dataset.py
python 04_Kode/01_preprocess_split.py
~~~

The audit creates local statistics and a topic table. The second script regenerates the files in 03_Dataset/splits_145. Compare summary.csv with the committed version using git diff. The manifest records the source row and split membership. The audit JSON lists file checksums, topic aliases, excluded topics, Python version and seed.

## Evaluation design

Keep 2,199 of 2,240 documents after excluding five AI-only topics. Seed 42 controls both splits. The random split matches the counts of Wikipedia and both Gemma 4 variants in the topic-disjoint split. Six topic mappings keep translations and selected related concepts together, leaving 139 groups for 145 labels.

| Split | Train | Validation | Test | Test topics also in training |
| --- | ---: | ---: | ---: | ---: |
| Random | 1540 | 330 | 329 | 127 of 127 |
| Cross-topic | 1540 | 330 | 329 | 0 of 21 |

Use only text as input and label as target (0 Wikipedia, 1 Gemma). Fit vocabulary and TF-IDF on each training partition separately. Select configurations on validation data and reserve test data for final evaluation. Comparisons include logistic regression, CNN, BiLSTM and CNN-BiLSTM.

## Scope and attribution

The classes differ in source and formatting. Scores may reflect source style. Topic partitions do not eliminate all semantic similarity, and test examples differ between scenarios. This dataset cannot establish authorship of individual student papers.

Source: M. J. Kusuma (2026), [DETECTAI Indonesian](https://huggingface.co/datasets/shouwiku/detectai-indonesian). Refer to the source for citation and reuse terms. Raw text and article PDFs are excluded.

Codex assisted with implementation, experiment execution, analysis, repository documentation and manuscript drafting. The scope of that assistance is disclosed in the draft manuscript.

## Run in Google Colab

Open 04_Kode/00_Colab_Environment.ipynb using File > Upload notebook at https://colab.research.google.com/. Choose Runtime > Run all. No GitHub credentials or Drive mount are required. The notebook includes the preparation script from 3594542, verifies six CSV hashes and checks PyTorch and scikit-learn on synthetic inputs. CPU is sufficient. Use a GPU if available for later training.

The session writes environment.json and versions.txt under uas_detectai_145. Save these before disconnecting. Package versions are detected at run time. No scores from the synthetic check belong in the paper.

## Validation baseline

Sections 8-11 of the Colab notebook fit separate training vocabularies and pad or truncate to 256 tokens. A separate TF-IDF pipeline uses unpadded text, word and punctuation unigrams/bigrams with document frequency at least two, and L2 logistic regression. This step uses validation data only. See 05_Hasil/baseline_tokens.csv and baseline_validation.csv for observed CPU results (scikit-learn 1.6.1). Matrix rows are actual and columns predicted, in Wikipedia then Gemma order. The ZIP produced by Colab includes encoded documents and is for local use only. AI assistance included tokenization, baseline implementation and validation.

## Text CNN validation

Run the notebook through sections 12 and 13. The CNN uses 128-dimensional embeddings, 64 width-3 filters, max pooling over valid windows only, a 32-unit ReLU layer and dropout 0.3. Select weights by minimum validation BCE with patience 3. Training uses Adam (0.001), batch 32, seed 42, up to 15 epochs. Elapsed time includes epoch-end train and validation passes. Test scores are reported separately in 05_Hasil/final/test_metrics.csv. See 05_Hasil/cnn for metrics, curves and histories. Download private archives from the runtime before disconnecting. AI assistance extended to CNN implementation, execution and reporting.

## Final experiments

Run the complete notebook on Colab CPU. Sections 16-18 train both recurrent architectures and evaluate all four frozen models. Use the same seed and split hashes. Use Python and package versions recorded in 05_Hasil/final/environment.json. Individual times and scores can vary by runtime. Save the private ZIP files from uas_detectai_145.

## Audit a new run

1. In the Colab file pane, open `uas_detectai_145` and download Anggun_Evaluation_145.zip after section 18 finishes. The archive includes per-document predictions, eight test summaries and six training histories. Keep it private.
2. In the same checkout where you ran the two preparation scripts, place the ZIP in the repository root. Run the following commands from that root, with assertions enabled.

~~~sh
python -m zipfile -e Anggun_Evaluation_145.zip work/evaluation
python 04_Kode/02_audit_final.py --results work/evaluation
~~~

The audit checks 658 test rows across two partitions, label alignment, probability thresholds, confusion counts, macro metrics and checkpoint selection. Expect "Verified eight evaluations." Compare work/evaluation/test_metrics.csv with [the original run](05_Hasil/final/test_metrics.csv) by mode and model. Report score differences along with runtime and package versions. The original run used seed 42 on CPU. Hardware, library builds and floating-point differences can affect early stopping. Keep texts, weights, encoded inputs and per-document predictions outside Git.

## License

The [MIT License](LICENSE) covers the project code. The DETECTAI dataset and external dependencies retain their respective terms.

## Reproduction check for v1.0-uas

A fresh Windows CPU run executed the notebook cells in order with seed 42, Python 3.13.5, PyTorch 2.14.1, scikit-learn 1.6.1, NumPy 2.4.6, pandas 2.2.3 and Matplotlib 3.10.0. The run used two OpenMP and MKL threads and one OpenBLAS thread. All six partition hashes matched the original Colab run. Both evaluation archives passed the eight model/split checks.

| Test macro-F1 (%) | Colab random | Rerun random | Colab cross-topic | Rerun cross-topic |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 99.09 | 99.09 | 96.35 | 96.35 |
| CNN | 97.26 | 97.26 | 94.83 | 94.83 |
| BiLSTM | 98.18 | 98.48 | 96.96 | 96.35 |
| CNN-BiLSTM | 95.44 | 95.13 | 96.05 | 96.05 |

Five of eight macro-F1 scores matched exactly. The largest absolute difference was 0.61 percentage points. The original BiLSTM lead over logistic regression on held-out topics narrowed to a tie at two decimal places, with logistic regression marginally ahead before rounding. The ranking of those two models was sensitive to the run. The committed tables and figures report the original Colab results.
