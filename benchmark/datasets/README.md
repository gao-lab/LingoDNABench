# Datasets & Preprocessing Guide (gLM Benchmark)


## Dataset Download

Run the download commands from `benchmark/`. Dataset directories go directly
under `benchmark/datasets/`. The public URL expects the release directory to
be extracted on the server under `/pub/LingoDNABench/`, with `datasets/` and
`BERT-155M-Series/` as direct children. On Luminary, copy the shared release into that
location from the repository root:

```bash
assets=/lustre/grp/gglab/share/liangyx_share/LingoDNABench
cp -a "$assets/datasets/." benchmark/datasets/
```

From `benchmark/`, if a mirror supplies PPI or EPI only as a tar archive, extract it inside
`benchmark/datasets/`. Each archive already contains its task directory.

```bash
for task in PPI EPI; do
  if [ ! -d "datasets/$task" ]; then
    tar -xf "datasets/$task.tar" -C datasets
  fi
done
```

All benchmark datasets are hosted at:

```text
http://ftp.cbi.pku.edu.cn/pub/LingoDNABench/datasets/
```

### Download with `wget`

```bash
wget -r -np -nH --cut-dirs=2 -R "index.html*"  \
  "http://ftp.cbi.pku.edu.cn/pub/LingoDNABench/datasets/"

```

The download link above is currently experiencing some accessibility issues. As a temporary alternative, the dataset can be downloaded from our FTP server:
```
ftp://ftp.gao-lab.org
Username: lingodnabench_download
Password: lingodnabench_download
```

We recommend using lftp for command-line downloading:
```
lftp -u lingodnabench_download,lingodnabench_download ftp://ftp.gao-lab.org \
  -e "mirror --continue --parallel=8 LingoDNABench/datasets ./datasets; quit"
```
The `--continue` option allows interrupted downloads to be resumed, while `--parallel=8` enables parallel downloading.

Alternatively, the FTP server can be accessed using an FTP client such as FileZilla.

> Note: This FTP server is provided as a temporary download mirror. The primary download link above will remain the preferred source once its accessibility issue is resolved.


## Datasets Information

The table below summarizes the tasks and dataset statistics.

<details>
<summary><strong>Click to expand the full dataset table</strong></summary>

<table>
  <thead>
    <tr>
      <th>Type</th>
      <th>Category</th>
      <th>Sequence length (bp)</th>
      <th>Number of data</th>
      <th>Output dim</th>
      <th>Description</th>
      <th>Task</th>
      <th>Reference</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3">Chromatin profiling</td>
      <td>Histone modification</td>
      <td>510</td>
      <td>5,446,162</td>
      <td>3,090</td>
      <td>ENCODE ChIP-seq data</td>
      <td>Classification</td>
      <td>https://www.encodeproject.org/</td>
    </tr>
    <tr>
      <td>DNA accessibility</td>
      <td>510</td>
      <td>3,530,399</td>
      <td>1,770</td>
      <td>ENCODE DNase-seq and ATAC-seq data</td>
      <td>Classification</td>
      <td>https://www.encodeproject.org/</td>
    </tr>
    <tr>
      <td>DNA methylation</td>
      <td>41</td>
      <td>5mC: 4,688; 6mA: 36,670</td>
      <td>1</td>
      <td>Detection of 5mC and 6mA modifications</td>
      <td>Classification</td>
      <td>https://www.biorxiv.org/content/10.1101/2024.08.16.608288v1</td>
    </tr>
    <tr>
      <td rowspan="7">Transcription regulation</td>
      <td>TFBS</td>
      <td>510</td>
      <td>2,075,603</td>
      <td>3,572</td>
      <td>ENCODE ChIP-seq data</td>
      <td>Classification</td>
      <td>https://www.encodeproject.org/</td>
    </tr>
    <tr>
      <td>Promoter</td>
      <td>300 / 70</td>
      <td>TATA: 6,130; non-TATA: 53,066; all: 59,196</td>
      <td>1</td>
      <td>-249~+50bp / -34~+35bp around TSS; includes TATA and non-TATA promoters</td>
      <td>Classification</td>
      <td>https://arxiv.org/abs/2306.15006</td>
    </tr>
    <tr>
      <td>Enhancer</td>
      <td>200</td>
      <td>Human: 12,639; Mouse: 13,378</td>
      <td>1</td>
      <td>Vista Enhancer Browser (241106). Split to 200 bp bins; CD-HIT removes high similarity (&gt;0.8). Tissue/stage: fb_e11.5 (pos) vs e11.5 (neg).</td>
      <td>Classification</td>
      <td>https://enhancer.lbl.gov/vista/</td>
    </tr>
    <tr>
      <td>Silencer</td>
      <td>200</td>
      <td>4,000</td>
      <td>1</td>
      <td>Candidate silencer prediction</td>
      <td>Classification</td>
      <td>https://github.com/xy-chen16/DeepSilencer, https://academic.oup.com/nar/article/49/D1/D221/5921294</td>
    </tr>
    <tr>
      <td>CRE activity</td>
      <td>230</td>
      <td>HepG2: 245,852; K562: 393,328</td>
      <td>1</td>
      <td>lentiMPRA activity for candidate promoters/enhancers in HepG2 and K562</td>
      <td>Regression</td>
      <td>https://www.nature.com/articles/s41586-024-08430-9</td>
    </tr>
    <tr>
      <td>Promoter–promoter interaction</td>
      <td>1000 + 1000</td>
      <td>tB: 162,391; Mon: 136,164; FoeT: 143,347; tCD4: 155,821; nCD4: 166,806; tCD8: 154,059</td>
      <td>1</td>
      <td>Promoter–promoter interaction in 6 cell types (tB, Mon, FoeT, tCD4, nCD4, tCD8)</td>
      <td>Classification</td>
      <td>https://academic.oup.com/nar/article/47/10/e60/5380496</td>
    </tr>
    <tr>
      <td>Enhancer–promoter interaction</td>
      <td>2000 + 1000</td>
      <td>tB: 176,096; Mon: 162,104; FoeT: 133,263; tCD4: 161,364; nCD4: 174,269; tCD8: 162,990</td>
      <td>1</td>
      <td>Enhancer–promoter interaction in 6 cell types (tB, Mon, FoeT, tCD4, nCD4, tCD8)</td>
      <td>Classification</td>
      <td>https://academic.oup.com/nar/article/47/10/e60/5380496</td>
    </tr>
    <tr>
      <td rowspan="5">Post-transcription regulation</td>
      <td>Polyadenylation signals</td>
      <td>600</td>
      <td>AATAAA: 22,602; all: 41,864</td>
      <td>1</td>
      <td>PolyA signal variants (including canonical AATAAA)</td>
      <td>Classification</td>
      <td>https://academic.oup.com/bioinformatics/article/38/17/4053/6633307</td>
    </tr>
    <tr>
      <td>Translation initiation sites</td>
      <td>600</td>
      <td>56,488</td>
      <td>1</td>
      <td>Translation initiation site prediction</td>
      <td>Classification</td>
      <td>https://academic.oup.com/bioinformatics/article/38/17/4053/6633307</td>
    </tr>
    <tr>
      <td>Splice site</td>
      <td>400</td>
      <td>Acceptor: 22,154; Donor: 21,945</td>
      <td>1</td>
      <td>Balanced, error-free. Negatives from exon/intron regions and GT/AG dinucleotides.</td>
      <td>Classification</td>
      <td>https://bmcbioinformatics.biomedcentral.com/articles/10.1186/s12859-021-04471-3</td>
    </tr>
    <tr>
      <td>Exon PSI</td>
      <td>400 + 400</td>
      <td>40,737</td>
      <td>56</td>
      <td>Percent spliced-in (PSI) across 56 tissues. Use the custom loss function in the dataset dictionary for training.</td>
      <td>Regression</td>
      <td>https://github.com/gao-lab/DNALingo-dev/blob/main/www.biorxiv.org/content/10.1101/2024.02.29.582810v2</td>
    </tr>
    <tr>
      <td>Intron retention</td>
      <td>600</td>
      <td>75,922</td>
      <td>1</td>
      <td>Alternative splicing: intron retention</td>
      <td>Classification</td>
      <td>https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1012755</td>
    </tr>
    <tr>
      <td>Gene expression</td>
      <td>Bulk RNA-seq</td>
      <td>2000</td>
      <td>21,700</td>
      <td>53</td>
      <td>53 GTEx tissues; promoter sequence (TSS -1k~+1k) predicts mRNA/lncRNA expression</td>
      <td>Regression</td>
      <td>https://www.nature.com/articles/s41592-021-01252-x</td>
    </tr>
    <tr>
      <td rowspan="4">Variant effect prediction</td>
      <td>Disease-related (coding)</td>
      <td>1</td>
      <td>122,237</td>
      <td>1</td>
      <td>ClinVar (240307) + GENCODE v44, GRCh38; SNVs labeled Pathogenic vs Benign</td>
      <td>Classification</td>
      <td>https://www.ncbi.nlm.nih.gov/clinvar/</td>
    </tr>
    <tr>
      <td>Disease-related (noncoding)</td>
      <td>1</td>
      <td>111,202</td>
      <td>1</td>
      <td>ClinVar (240307) + GENCODE v44, GRCh38; SNVs labeled Pathogenic vs Benign</td>
      <td>Classification</td>
      <td>https://www.ncbi.nlm.nih.gov/clinvar/</td>
    </tr>
    <tr>
      <td>Transcription-related (eQTL)</td>
      <td>1</td>
      <td>108 ~ 5,480</td>
      <td>1</td>
      <td>eQTLs and negatives in 49 GTEx tissues; GRCh38</td>
      <td>Classification</td>
      <td>https://www.nature.com/articles/s41592-021-01252-x</td>
    </tr>
    <tr>
      <td>Transcription-related (MPRA)</td>
      <td>1</td>
      <td>21,000</td>
      <td>1</td>
      <td>K562 &amp; HepG2; sampled 210k (pos:neg = 1:20) from REVA; GRCh38</td>
      <td>Classification</td>
      <td>https://academic.oup.com/gpb/article/19/4/590/7230396</td>
    </tr>
  </tbody>
</table>

</details>

---

## Data Processing

### Default setting (all tasks unless stated otherwise)

- `train/dev/test_data_0.txt`: DNA sequences (one per line).
- `train/dev/test_label.txt`: labels aligned with `data_0` (one per line).

In the benchmark workflow:
1. **Convert sequences → gLM embeddings** (per model).
2. **Train a downstream adapter / predictor** using embeddings + labels.

### Expression level prediction (Gene expression)

- `train/dev/test_data_0.txt`: DNA sequences (one per line).
- `train/dev/test_target.npy`: regression targets (`N × 53`).

### Exon PSI prediction (dual-input regression)

- `train/dev/test_data_0.txt` and `train/dev/test_data_1.txt`: two aligned DNA sequences per sample.
- `train/dev/test_target.npy`: regression targets (`N × 56`).

> The PSI task typically requires a **custom loss**; use the loss function provided with the dataset metadata/dictionary.

### PPI / EPI (Promoter–promoter / Enhancer–promoter interaction)

- `train/dev/test_data_0.txt` and `train/dev/test_data_1.txt`: dual-input sequences (paired inputs for each sample).
- For large datasets, PPI/EPI data are **sharded into files of 5,000 records each** to enable streaming during training:
  - `train_data_0-split-xxx.txt`, `train_data_1-split-xxx.txt`
  - `dev_data_0-split-xxx.txt`, `dev_data_1-split-xxx.txt`
  - `test_data_0-split-xxx.txt`, `test_data_1-split-xxx.txt`

**Embedding extraction note:** For PPI/EPI tasks, embeddings should be saved in **`.h5`** format (rather than `.npy`) to ensure compatibility with downstream evaluation scripts (e.g., `script/benchmark-PPI-PEI.py`). The embedding extraction script supports `.h5` output and will automatically handle sharded inputs.

### TFBS / DNA accessibility / Histone modification (TFRecord pipeline)

Due to dataset size, embeddings are converted into **TFRecords** for efficient TensorFlow input pipelines.

Typical steps:
1. Prepare and split sequences into the shard sizes below.
2. Extract embeddings and write TFRecords.
3. Train via TF pipeline.

Use these values for the shared release BED files. The shard sizes match the
split counts expected by the three evaluation scripts.

| Dataset directory | BED prefix | Targets | Sequences per shard |
| --- | --- | ---: | ---: |
| `TFBS` | `TFBS` | 3572 | 25000 |
| `DNA_accessibility` | `ACC` | 1770 | 50000 |
| `HM` | `HM` | 3090 | 50000 |

Run preprocessing from `benchmark/datasets/`:

```bash
conda install bioconda::bedtools=2.26.0
wget -c https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_49/GRCh38.primary_assembly.genome.fa.gz
gunzip GRCh38.primary_assembly.genome.fa.gz
mv  GRCh38.primary_assembly.genome.fa ../data
# 1) Prepare Basset-style sequence shards
# sh script/01_process_basset_data.sh <feature_name> <input_dir> <output_dir> <reference_fasta>
sh script/01_process_basset_data.sh TFBS ./TFBS ./TFBS ../data/GRCh38.primary_assembly.genome.fa

# 2) Split into chunks and write index files / metadata
# python script/02_process_basset_data.py <feature_name> <input_dir> <output_dir> <output_dim> <split_size>
python script/02_process_basset_data.py TFBS ./TFBS ./TFBS 3572 25000
```

Run embedding extraction and TFRecord writing from `benchmark/`. For accessibility, set `input_dir=./datasets/DNA_accessibility` and `feature_name=ACC`. The converter uses the evaluator’s `CA_DNase_ATAC` TFRecord prefix.

```bash
model_name="nucleotide-transformer-2.5b-multi-species"
model_type="nt"          # e.g., nt / dnabert2 / ...
layer=-1
embedding_len=510        # bp length for TFBS/Accessibility/Histone
token_len=$((embedding_len / 6 + 1))  # for non-overlapped 6-mer models (adjust per tokenizer)

input_dir="./datasets/TFBS"
feature_name="TFBS"
mkdir -p "${input_dir}/${model_name}/tfrecords"
output_dir="${input_dir}/${model_name}"

for split in train valid test; do
  for seq_file in "${input_dir}/${feature_name}_${split}_"*.seq; do
    [ -f "$seq_file" ] || { echo "Missing preprocessed $split shards" >&2; exit 1; }
    idx=${seq_file##*_}
    idx=${idx%.seq}
    python get-embeddings.py ./models "$model_type" "$model_name" "$seq_file" "$output_dir" "$token_len" "$layer"
    python datasets/script/03_embed2tfr.py "$idx" "$split" "$feature_name" "$model_name" "$layer" \
      "$output_dir" "$input_dir" "$output_dir/tfrecords"
  done
done
```

### Variant effect prediction

- `train/dev/test.vcf`: VCF sites.
- `train/dev/test_data_0.txt`: reference (pre-mutation) 512 bp sequence centered at the mutation site.
- `train/dev/test_data_1.txt`: alternate (post-mutation) 512 bp sequence centered at the mutation site.
- `train/dev/test_label.txt`: labels.

For **zero-shot** evaluation, you can merge train/dev/test splits.  
The provided split is retained to enable optional adapter tuning experiments.

