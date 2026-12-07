"""Read text prompts from Hugging Face or a user-supplied file."""

import csv
import json
from pathlib import Path

DEFAULT_PROMPT_DATASET = "Gustavosta/Stable-Diffusion-Prompts"
PROMPT_COLUMNS = ("prompt", "text", "caption", "content")


def add_prompt_arguments(parser, *, split):
    group = parser.add_argument_group("prompts")
    source = group.add_mutually_exclusive_group()
    source.add_argument("--prompt", help="Use one prompt for the whole run.")
    source.add_argument(
        "--prompt-file",
        type=Path,
        help="Read prompts from a text, CSV, TSV, JSON, JSONL, or Parquet file.",
    )
    group.add_argument("--prompt-dataset", default=DEFAULT_PROMPT_DATASET)
    group.add_argument("--prompt-dataset-file", default=f"data/{split}.parquet")
    group.add_argument("--prompt-column", help="Prompt column in a tabular file.")


def _column(columns, requested):
    names = {name.strip().lower(): name for name in columns}
    candidates = (requested.lower(),) if requested else PROMPT_COLUMNS
    for candidate in candidates:
        if candidate in names:
            return names[candidate]
    if not requested and len(names) == 1:
        return next(iter(names.values()))
    raise ValueError("Specify --prompt-column. Available columns: " + ", ".join(columns))


def _load_prompt_file(path, column):
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        from pyarrow import parquet

        file = parquet.ParquetFile(path)
        name = _column(file.schema_arrow.names, column)
        return file.read(columns=[name]).column(name).to_pylist()
    if suffix in {".csv", ".tsv"}:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t" if suffix == ".tsv" else ",")
            name = _column(reader.fieldnames or [], column)
            return [row[name] for row in reader]
    if suffix in {".jsonl", ".json"}:
        text = path.read_text(encoding="utf-8-sig")
        if suffix == ".jsonl":
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            rows = json.loads(text)
            if isinstance(rows, dict):
                rows = rows[_column(rows.keys(), column)]
        if rows and isinstance(rows[0], dict):
            name = _column(rows[0].keys(), column)
            return [row.get(name) for row in rows]
        return rows
    return path.read_text(encoding="utf-8-sig").splitlines()


def load_prompts(args):
    if args.prompt is not None:
        return [args.prompt]
    path = args.prompt_file
    if path is None:
        from huggingface_hub import hf_hub_download

        path = Path(
            hf_hub_download(
                repo_id=args.prompt_dataset,
                repo_type="dataset",
                filename=args.prompt_dataset_file,
                local_files_only=args.local_files_only,
            )
        )
    prompts = [
        row.strip()
        for row in _load_prompt_file(path, args.prompt_column)
        if isinstance(row, str) and row.strip()
    ]
    if not prompts:
        raise ValueError(f"No usable prompts in {path}.")
    return prompts
