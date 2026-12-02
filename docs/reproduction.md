# Reproduce the Saturn benchmarks

[Back to Saturn](../README.md) · [Experiment notes and ablations](experiments.md)

Run the commands from the repository root after installing [the requirements](../requirements.txt). The training commands write model-only checkpoints under `artifacts/` and emit metrics as JSON. The scoring commands emit JSON to standard output. The reported runs used CPU FP32, four threads for training, and one thread for neural streaming. Training seeds are 7, 19, and 42.

## Symbolic recall

The first command compares the banked table with attention over the same explicit writes. The second exercises the table at its full stream length. The default four banks and 256 slots per bank use 24 KiB of packed state.

```sh
python -m saturn.benchmark --lengths 4096
python -m saturn.stream_benchmark --lengths 1000000
```

## Learned recall

Train on the marked token grammar with 64 bindings, 128 rewrites, and unmarked distractors. The evaluation increases the prefix to 256 rewrites and fills every gap pair slot with a random unmarked pair. Its two episodes per checkpoint produce 144 queries across the three seeds.

```sh
python -m saturn.train --architectures delta --device cpu --seeds 7 19 42 --layers 1 --length 768 --batch-size 4 --steps 300 --eval-lengths 768 1024 --eval-batch-size 8 --eval-batches 8 --address-width 128 --value-width 8 --recall-bindings 64 --recall-rewrites 128 --recall-queries 48 --recall-pair-noise 0.125 --hide-query-answers --query-loss-weight 0.9 --write-gate sparse --write-gate-combine product --write-gate-bias -1 --address-separation-weight 20 --memory-drift-weight 0.3 --gap-write-rate-weight 1 --write-context-margin-weight 0.1 --checkpoint-dir artifacts/recall
python -m saturn.eval_recall --checkpoints artifacts/recall/delta-seed7.pt artifacts/recall/delta-seed19.pt artifacts/recall/delta-seed42.pt --bindings 64 --rewrites-per-key 4 --queries 24 --lengths 1536 --pair-noise 0.25 --stream-lengths 1000000 --stream-pair-noise 1 --stream-measure-drift --stream-eval-repeats 2 --seed 3771
```

In each checkpoint's `results`, use the entries with `mode` set to `stream`. Add `correct` and `queries` across the `earlier` and `later` groups. The `original` and `rewritten` groups report the same queries by rewrite status. `relative_memory_drift` measures matrix change between the end of the write prefix and the end of the gap.

## WikiText-2

Get the raw train and validation Parquet files and save them locally as `train.parquet` and `validation.parquet`. [Pinned WikiText-2 files](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)

With `pyarrow` available (`python -m pip install pyarrow`), run this Python snippet from the directory containing the Parquet files. It preserves blank rows and checks the reconstructed bytes before writing each split.

```python
import hashlib
from pathlib import Path

import pyarrow.parquet as pq

expected = {
    "train": "57f3eb280cfe78d8cebe3aa76d7416607845416e22464dd9709ccb487f8d7b92",
    "validation": "fbf387067edf87fc0f11e8cc1708be8ff6c944f6eeb98c1e34140c8a95629a00",
}
for split, digest in expected.items():
    rows = pq.read_table(f"{split}.parquet", columns=["text"]).column("text").to_pylist()
    data = "".join(row if row.endswith("\n") else f"{row}\n" for row in rows)
    content = data.encode("utf-8").replace(b"\r\n", b"\n")
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"{split} does not match the benchmark split")
    Path(f"{split}.txt").write_bytes(content)
```

From the repository root, with the resulting files named `train.txt` and `validation.txt`, train the models without decay, with decay, and with a fixed attention window.

```sh
python -m saturn.train --text train.txt --eval-text validation.txt --architectures delta --device cpu --write-gate sparse --length 256 --batch-size 8 --eval-batch-size 8 --eval-lengths 256 1024 2048 --eval-batches 16 --steps 500 --checkpoint-dir artifacts/delta
python -m saturn.train --text train.txt --eval-text validation.txt --architectures delta --device cpu --write-gate sparse --delta-half-life 64 --delta-decay writes --length 256 --batch-size 8 --eval-batch-size 8 --eval-lengths 256 1024 2048 --eval-batches 16 --steps 500 --checkpoint-dir artifacts/delta-64
python -m saturn.train --text train.txt --eval-text validation.txt --architectures memory_attention --device cpu --attention-window 14 --length 256 --batch-size 8 --eval-batch-size 8 --eval-lengths 256 1024 2048 --eval-batches 16 --steps 500 --checkpoint-dir artifacts/window-14
```

Score the continuous validation prefix. Each example uses seed 19. Repeat for seeds 7 and 42 and take the median of `bits_per_byte`. Continuous scoring needs one more byte than the input length to supply the final target.

```sh
python -m saturn.model_benchmark --checkpoint artifacts/delta/delta-seed19.pt --input-text validation.txt --teacher-forced --lengths 1000000 --chunk 512
python -m saturn.model_benchmark --checkpoint artifacts/delta/delta-seed19.pt --input-text validation.txt --teacher-forced --lengths 1000000 --chunk 512 --delta-half-life 1024 --delta-decay writes
python -m saturn.model_benchmark --checkpoint artifacts/delta-64/delta-seed19.pt --input-text validation.txt --teacher-forced --lengths 1000000 --chunk 512
python -m saturn.model_benchmark --checkpoint artifacts/window-14/memory_attention-seed19.pt --input-text validation.txt --teacher-forced --lengths 1000000 --chunk 512 --compact-values
```

For the longer-window comparison, change the delta training commands to `--length 1024 --batch-size 2`, keep `--eval-batch-size 8`, and choose new checkpoint directories. The third 1,024-byte variant trains with `--delta-half-life 1024 --delta-decay writes`.

## Two delta half-lives

Repeat the learned-recall and WikiText-2 delta training commands above with each of the following settings, using a separate checkpoint directory for each workload and setting. For the text runs, use the 256-byte training window and use only the decay flags in the chosen row. Keep the same dimensions, thread counts, and seeds across all three settings.

| Setting | Training flags |
| --- | --- |
| Fast | `--delta-half-life 64 --delta-decay writes` |
| Slow | `--delta-half-life 1024 --delta-decay writes` |
| Two half-lives | `--delta-half-life 64 --delta-slow-half-life 1024 --delta-decay writes` |

Run the same recall sweep on each set of recall checkpoints. For WikiText-2, score the first million next-byte predictions with `--teacher-forced --lengths 1000000 --chunk 512` on each trained checkpoint and use its saved decay settings. Compare recall counts, median bits per byte, and persistent state bytes across settings.

## Streaming generation

Use a byte checkpoint and time generation after prefill. `--last-logit-only` reduces the amount of work done during prefill. The `--lengths` budget includes both the prompt and the generated tokens.

```sh
python -m saturn.model_benchmark --checkpoint artifacts/delta/delta-seed19.pt --input-text validation.txt --lengths 1000000 --chunk 512 --last-logit-only --delta-half-life 1024 --delta-decay writes
```

The benchmark reports prefill rate, median and p95 decode latency, and persistent state bytes. Compare throughput on the same hardware, with the same thread count, dtype, and input prefix.
