# Alu/exon token prediction

Final sequence inputs and **mean predicted probability** for each model.
No genome download, annotation processing, matching, plotting or statistical testing is needed here.
This is a within-model Alu/exon comparison, not a mutual-information estimator or cross-model accuracy ranking.

## Final data

- **data/paired_sequences.tsv**: the actual sequences, one Alu/exon pair per row.
  Columns: cohort, pair_id, alu_id, exon_id, alu_sequence, exon_sequence.
- **data/mean_predictions.tsv**: final, already-computed results for all 13 models and controls.
  Columns: cohort, pair_id, model, alu_mean_predicted, exon_mean_predicted.

There are 1,000 pairs in each cohort and 3,605 unique 200-bp windows in total.
IDs are chrom:start-end, using 0-based, half-open GRCh38 coordinates.
All sequences are reference-forward A/C/G/T strings.

The primary cohort matches chromosome, length and GC fraction (absolute difference ≤0.02).
The conservation_matched cohort additionally matches mean 100-way phyloP (difference ≤0.10),
retaining all 902 original pairs at the stricter 0.05 threshold and adding 98 pairs.
Alu annotations came from RepeatMasker and exons from GENCODE v44 protein-coding genes/transcripts.
Alu parents do not overlap annotated exons; exon parents do not overlap annotated repeats.
The cohorts share some windows and are not independent replication datasets.
The conservation extension was designed after earlier results, without reading model scores during matching.

## What is the mean predicted value?

For each observed target token, retain the model's **native DNA-sequence output IDs** (G):
complete k-mers/BPE pieces and N where present, excluding control, annotation,
protein/text and unused outputs. This set is fixed for a model, not target-specific.

~~~text
p_target = exp(logit_of_observed_token) / sum(exp(logits[G]))
mean_predicted = mean(p_target over the scorable tokens in one window)
~~~

Normalization is done **per token before averaging**. BPE tokens are not split into bases,
and candidates are not restricted to the target's length. Inputs contain no N,
but a model's native N output token is still included in G.
This probability is not top-1 accuracy. The uniform reference is 1/len(G), not always 0.25.

| Model name for --model | Prediction | Native tokens | DNA output IDs | Target scoring |
|---|---|---|---:|---|
| Shared-RW | MLM | 1-mer | 5 | CLS + DNA + EOS; mask each target |
| ModelM | MLM | 1-mer | 5 | CLS + DNA + EOS; mask each target |
| ModelH | MLM | 1-mer | 5 | CLS + DNA + EOS; mask each target |
| HyenaDNA | CLM | 1-mer | 5 | Left context; omit the first token |
| Caduceus | MLM | 1-mer | 5 | Native DNA + SEP; restore shared weights; mask each target |
| DNABERT3mer | MLM | Overlapping 3-mer | 64 | Mask every token overlapping the target's nucleotide span |
| DeepGENE | MLM | BPE | 4,091 | Native CLS, SEP prefix; mask each complete target |
| DNABERT2 | MLM | BPE | 4,091 | Native CLS + DNA + SEP; mask each complete target |
| OmniNA | CLM | BPE | 8,895 | Native BOS + DNA; predict every DNA token, including the first |
| LucaOne | MLM | Gene-alphabet 1-mer | 5 | Original gene-mask logits, not the protein output vocabulary |
| NT-2.5B-MS | MLM | Non-overlapping 6-mer | 4,101 | Native CLS prefix; score all 33 complete 6-mers |
| GENERator | CLM | Non-overlapping 6-mer | 4,096 | Left context; score 32 targets after the first context token |
| Evo2 | CLM | DNA byte/1-mer | 5 | Left context; omit the first token |

MLM: evaluate each target in a separately masked copy; an internal overlapping 3-mer target
requires masking up to five tokens to avoid leakage.
CLM: insert no MASK; logits at position j-1 predict token j.
The 6-mer models use the first 198 bp of each window and discard the trailing 2 bp.
No model receives flanking sequence outside the supplied window, no annotation prompt is added,
and no sequence is reverse-complement averaged.

Shared-RW uses the supplied model_init_666.pt.
ModelM and ModelH use the same 1-mer scoring with their final pretrained checkpoints.
It is one Lingo BERT-155M initialization, not an architecture-matched control for every gLM.
Only DNA **sequence** tokens are retained: NT includes its 4,096 six-mers plus A/T/C/G/N,
whereas GENERator annotation tokens such as <cds> are excluded.

## Read the final results without running a model

~~~python
import pandas as pd

scores = pd.read_csv("data/mean_predictions.tsv", sep="\t")
print(scores.groupby(["cohort", "model"])[["alu_mean_predicted", "exon_mean_predicted"]].mean())
~~~

Each result row refers to one pair; each of its two means is calculated over one window's targets.
Repeated windows across cohorts have the same score. Do not pool tokens across windows:
the experiment gives each window equal weight.

## Recompute from sequences

Run from this directory, in the model's validated environment, with its local checkpoint.
The script does not download checkpoints or train models.
See [model downloads/environments](../../benchmark/README.md) and the existing
[Shared-RW model implementation](../../pretrain_gLM/BERT/model.py).

~~~bash
python mask-token-prediction.py \
  --model DNABERT2 --checkpoint ../../benchmark/models/DNABERT-2-117M \
  --input data/paired_sequences.tsv --output DNABERT2.mean_predictions.tsv
~~~

The same command works for Caduceus, HyenaDNA, DNABERT3mer, OmniNA,
NT-2.5B-MS and GENERator by changing the model name and checkpoint directory.

Use the [downloaded BERT-155M-Series directory](../pretrain_application_alignment/README.md#checkpoints-and-loss) for Shared-RW, Model M and Model H.

~~~bash
series_dir=../pretrain_application_alignment/BERT-155M-Series

python mask-token-prediction.py --model Shared-RW \
  --checkpoint "$series_dir/Shared-RW/model_init_666.pt" \
  --output Shared-RW.mean_predictions.tsv --batch-size 32

# Model M (multispecies) and Model H (human-only), final checkpoints.
python mask-token-prediction.py --model ModelM \
  --checkpoint "$series_dir/model_M/model_8_711981.pt" \
  --output ModelM.mean_predictions.tsv --batch-size 128

python mask-token-prediction.py --model ModelH \
  --checkpoint "$series_dir/model_H/model_18.pt" \
  --output ModelH.mean_predictions.tsv --batch-size 128

python mask-token-prediction.py --model DeepGENE \
  --checkpoint ../../benchmark/models/DeepGene-main/model/pretrain_params_epoch_20 \
  --code-path ../../benchmark/models/DeepGene-main/PanGeneGraphTrans \
  --tokenizer-path ../../benchmark/models/DeepGene-main/data/vocab/tokenizer.json \
  --output DeepGENE.mean_predictions.tsv

python mask-token-prediction.py --model LucaOne \
  --checkpoint models/LucaOne/checkpoint-directory \
  --code-path models/LucaOneApp-master --output LucaOne.mean_predictions.tsv

# Use the separate, validated Evo2 A100-compatible environment.
python mask-token-prediction.py --model Evo2 \
  --checkpoint ../../benchmark/models/evo2_7b/evo2_7b.pt --output Evo2.mean_predictions.tsv
~~~
Use --cohort primary or --cohort conservation_matched for a single cohort.
Use --limit-pairs 1 for a small test; omit it for the final results.

