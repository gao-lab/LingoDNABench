"""Initialize and run the GPN-MSA random-weight VEP control."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory


def initialize(config_dir, output):
    from gpn import register_auto_classes
    from transformers import AutoConfig, AutoModelForMaskedLM, set_seed

    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    register_auto_classes("msa")
    config = AutoConfig.from_pretrained(config_dir, local_files_only=True)
    set_seed(666)
    model = AutoModelForMaskedLM.from_config(config)
    model.save_pretrained(output, safe_serialization=True)


def score(vcf, msa, model, output, batch_size):
    import pandas as pd
    from gpn.arguments import CheckpointArguments
    from gpn.msa.inference import MLMforLogitsModel, logits
    from transformers import TrainingArguments

    if not msa.is_dir():
        raise ValueError("Provide the extracted MSA Zarr directory")
    variants = []
    with vcf.open() as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            chrom, pos, _, ref, alt, *_ = line.rstrip().split("\t")
            if ref not in set("ACGT") or alt not in set("ACGT") or ref == alt:
                raise ValueError(f"Expected a biallelic SNV at {chrom}:{pos}")
            variants.append((chrom, int(pos), ref, alt))
    if not variants:
        raise ValueError("The VCF contains no variants")

    # Trainer must preserve the batch dimension for a final singleton batch.
    original_forward = MLMforLogitsModel.forward

    def forward(self, *args, **kwargs):
        return {"logits": original_forward(self, *args, **kwargs)}

    MLMforLogitsModel.forward = forward
    try:
        with TemporaryDirectory(prefix="gpn-msa-rw-") as scratch:
            raw = Path(scratch) / "logits.parquet"
            logits(str(vcf), str(msa), 128, str(model), raw,
                model_revision=None, split="test", is_file=True,
                training_arguments=TrainingArguments(
                    output_dir=str(Path(scratch) / "trainer"),
                    per_device_eval_batch_size=batch_size, seed=666, report_to=[]),
                checkpoint_arguments=CheckpointArguments())
            bases = pd.read_parquet(raw)
    finally:
        MLMforLogitsModel.forward = original_forward
    if len(bases) != len(variants):
        raise ValueError("GPN output row count differs from the input VCF")

    frame = pd.DataFrame(variants, columns=["chrom", "pos", "ref", "alt"])
    base_index = {base: i for i, base in enumerate("ACGT")}
    values = bases[list("ACGT")].to_numpy()
    row = range(len(frame))
    frame["score"] = (
        values[row, frame.alt.map(base_index)] - values[row, frame.ref.map(base_index)]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="Save seed-666 random model weights")
    init.add_argument("--config-dir", required=True, type=Path)
    init.add_argument("--output", required=True, type=Path)
    inference = commands.add_parser("score", help="Score variants with official GPN logits")
    inference.add_argument("--vcf", required=True, type=Path)
    inference.add_argument("--msa", required=True, type=Path)
    inference.add_argument("--model", required=True, type=Path)
    inference.add_argument("--output", required=True, type=Path)
    inference.add_argument("--batch-size", type=int, default=25)
    args = parser.parse_args()
    if args.command == "init":
        initialize(args.config_dir, args.output)
    else:
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        score(args.vcf, args.msa, args.model, args.output, args.batch_size)


if __name__ == "__main__":
    main()
