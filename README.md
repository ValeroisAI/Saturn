# Saturn

Saturn is a PyTorch research project for **bounded-memory sequence modeling**. It measures how much a decoder can remember when the state it carries has a fixed size, even as a stream grows to a million tokens.

[Quick start](#quick-start) · [Measure a decoder](#train-and-score-a-decoder) · [Results](#results) · [Architecture](#architecture) · [Reproduce the experiments](docs/reproduction.md)

## Quick start

Use Python 3.10+ and run these commands from the repository root in a virtual environment. The requirements install PyTorch. The example runs on CPU.

```sh
python -m pip install -r requirements.txt
python -m saturn.benchmark --lengths 4096 --seeds 7 --repeats 3
```

The benchmark compares a symbolic key/value table with full attention. Each `results` row names its `workload`. The `reuse` workload revisits the same keys, and `expanding` adds distinct keys that compete for slots. Compare `reflex.state_bytes` and `attention.state_bytes` for memory use, and check `quality` for correct results by query group.

### Train and score a decoder

Train a small byte model on this README and score the first 512 next-byte predictions on the separate reproduction guide. The decoder uses two half-lives, 64 and 1,024 active writes, in one recurrent matrix.

```sh
python -m saturn.train --text README.md --eval-text docs/reproduction.md --architectures delta --device cpu --write-gate sparse --delta-half-life 64 --delta-slow-half-life 1024 --delta-decay writes --seeds 7 --steps 12 --length 64 --batch-size 2 --eval-lengths 64 --eval-batches 2 --checkpoint-dir artifacts/readme-dual
python -m saturn.model_benchmark --checkpoint artifacts/readme-dual/delta-seed7.pt --input-text docs/reproduction.md --teacher-forced --lengths 512 --chunk 128
```

Look for `bits_per_byte` and `persistent_state_tensor_bytes` in the scoring report. The model carries its state across all four chunks. This small run checks training, checkpoint loading, and streaming evaluation. Use a fresh checkpoint directory for each training run. For a corpus-scale comparison, use the pinned WikiText-2 splits. [Corpus setup and full training commands](docs/reproduction.md#wikitext-2)

## Results

### Two half-lives at a fixed memory budget

The comparison trains separate models for synthetic recall and WikiText-2, using seeds 7, 19, and 42 for each setting. Recall counts come from six **one-million-token** streams with 64 bindings, 256 rewrites, and dense unmarked distractors. Text scores are medians over the first **one million next-byte predictions** in the official validation split. Lower bits per byte is better.

| Half-life in active writes | Synthetic recall | WikiText-2 bits/byte |
| --- | ---: | ---: |
| 64 | 124/144 | **2.58111** |
| 1,024 | **141/144** | 2.59955 |
| 64 and 1,024 | 136/144 | 2.60233 |

The split model recovered 12 more queries than the 64-write setting. The 1,024-write setting outperformed the split model on both tasks in this comparison. All three carried **4,864 B** in the recall runs and **9,728 B** in the text runs. [Experimental setup](docs/experiments.md#two-half-lives-in-one-delta-matrix) · [Reproduction commands](docs/reproduction.md#two-delta-half-lives)

### Other reference points

- **Symbolic capacity.** A 24 KiB table retained 192/192 sampled hot bindings after one million writes with 64 reused keys. With mostly new keys, it retained 168/192 hot probes and 0/192 oldest probes. [Symbolic capacity results](docs/experiments.md#one-million-token-context)
- **Comparable text state.** A 14-token shared-feature attention window scored 2.6006 bits/byte with 9,960 B of state. Sparse Delta without decay scored 2.6557 with 9,728 B. [Window comparison](docs/experiments.md#fixed-window-attention-at-a-comparable-state-budget)
- **CPU streaming.** On the same three text checkpoints, a scan optimization raised median last-logit prefill from 175.6K to 189.0K bytes/s and lowered median decode latency from 472 to 447 µs on a Ryzen 7 7800X3D with one thread. [CPU streaming results](docs/experiments.md#reducing-the-cost-of-decay)

State measurements count only the tensors carried between chunks or the symbolic table's packed slots. The results cover a marked synthetic grammar and a byte-level text corpus. Retrieval from natural text remains an open experiment.

## Architecture

Delta learns where to write and how strongly to write. At each write, it reads the current value at the chosen address, computes the error, and uses that error to update an address-by-value matrix. The recurrent decoder carries this matrix and a short local token history between chunks.

```mermaid
flowchart LR
    A[Learned addresses and write gate] --> F[Fast value columns]
    A --> S[Slow value columns]
    V[Value projection] --> F
    V --> S
    F --> R[Read and output projection]
    S --> R
```

`--delta-slow-half-life` divides the existing matrix along its value axis. The first half of the columns uses `--delta-half-life` and the remaining columns use the longer half-life. Both groups share the same addresses, write gate, and block triangular solve. With `--delta-decay writes`, zero-write spans preserve both groups.

| Model | State carried between chunks |
| --- | --- |
| `reflex` | A learned diagonal recurrent state and short convolution history |
| `delta` | An address-by-value matrix and short convolution history |
| `attention` | A RoPE key/value cache, bounded when a causal window is configured |
| `memory_attention` | A key/value cache built from the same learned memory features as Delta, with optional windowing and compact cached values |

## Commands and source

| Command | Use it to |
| --- | --- |
| `python -m saturn.benchmark --help` | Compare symbolic lookup and attention on a fixed prefix |
| `python -m saturn.stream_benchmark --help` | Measure symbolic capacity and evictions over long streams |
| `python -m saturn.recall_benchmark --help` | Train associative memory on explicit read and write events |
| `python -m saturn.train --help` | Train byte-level or synthetic token models and save checkpoints |
| `python -m saturn.eval_recall --help` | Evaluate checkpoints on matched recall episodes |
| `python -m saturn.model_benchmark --help` | Measure prefill, generation, state size, and continuous byte loss |

Run the test suite with `python -m unittest discover -s tests -q`.

The core implementation is in [`saturn/model.py`](saturn/model.py), the blockwise scan in [`saturn/associative.py`](saturn/associative.py), and the symbolic table in [`saturn/memory.py`](saturn/memory.py). Full [experiment notes](docs/experiments.md) and [reproduction commands](docs/reproduction.md) are available in `docs/`. [Apache License 2.0](LICENSE)
