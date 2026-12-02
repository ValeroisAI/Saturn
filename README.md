# Saturn

Saturn is a PyTorch research prototype for **bounded-memory sequence modeling**. It compares fixed-size recurrent memory with full and sliding-window attention, using two workloads: retrieving key/value bindings from a stream and predicting the next byte of real text.

[Quick start](#quick-start) · [Results](#results) · [Reproduce the benchmarks](docs/reproduction.md) · [Experiment notes](docs/experiments.md)

## Quick start

Use Python 3.10+ and PyTorch 2.2+. Run from the repository root, ideally in a virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -q
python -m saturn.benchmark --lengths 4096 --seeds 7 --repeats 3
```

The benchmark emits JSON. Compare `reflex.state_bytes` with `attention.state_bytes` for the two packed memory footprints. In `quality`, the `reuse` workload shows what happens when the same keys recur, and `expanding` shows how old bindings disappear as new keys compete for slots.

To exercise training, checkpoint loading, and continuous byte prediction locally, use this README as a small input file. The trainer holds out its final 10%.

```sh
python -m saturn.train --text README.md --architectures delta --write-gate sparse --device cpu --seeds 7 --steps 12 --length 64 --batch-size 2 --eval-lengths 64 --eval-batches 2 --checkpoint-dir artifacts/quickstart
python -m saturn.model_benchmark --checkpoint artifacts/quickstart/delta-seed7.pt --input-text README.md --teacher-forced --lengths 512
```

The second command checks the scoring path on the first 512 bytes of the file. Use a separate validation file for a held-out continuous score. The benchmark reports `bits_per_byte`, scoring throughput, and the state carried between chunks.

## Results

### Synthetic recall over one million tokens

The learned delta decoder answered **142/144** held-out queries with **64 bindings, 256 rewrites**, and random unmarked key/value pairs filling the gap. It carried **4,864 bytes** of persistent state, and its memory matrix stayed unchanged through the gap. Across nine additional paired streams, delta with an inference half-life of **1,024 active writes** answered **212/216**, compared with **211/216** for the same checkpoints without decay. These streams use a synthetic grammar with explicit write and query markers.

The symbolic table is a separate experiment. A four-bank, 1,024-slot table used **24 KiB** of packed state and retained **192/192** sampled hot bindings at one million writes with 64 reused keys. In a distinct-key-heavy stream, it retained **168/192** hot probes and **0/192** oldest probes, with zero false hits.

### WikiText-2 byte prediction

Median loss on the first **1,000,000 next-byte predictions** in the official validation split, across three seeds. These two-layer text models used the same width and training budget of 1,024,000 bytes per seed. Lower bits per byte is better.

| Model and evaluation setting | Bits/byte | Persistent state |
| --- | ---: | ---: |
| Sparse delta, no decay | 2.6557 | 9,728 B |
| Shared-feature attention, 14-token window with compact values | 2.6006 | 9,960 B |
| Sparse delta, 1,024-write half-life applied at evaluation | 2.5965 | 9,728 B |
| Sparse delta, 64-write half-life used during training and evaluation | 2.5811 | 9,728 B |

The shorter half-life improved byte prediction in these runs, while a separate synthetic model trained with that setting scored **124/144** in the dense recall test. Applying decay only on positive writes preserves the matrix through an idle gap. Earlier bindings can still be weakened by later writes. The learned local mixer produced a small gain on sampled text windows and effectively tied static mixing on the continuous stream.

At the same training budget, increasing the training window from 256 to 1,024 bytes slowed training from roughly 105–110K to 71–72K bytes/s. The best continuous loss among the 1,024-byte recipes was **2.6556 bits/byte**, versus **2.5811** for the 256-byte recipe with a 64-write half-life. [Training-window results](docs/experiments.md#longer-training-windows-with-write-based-decay)

### CPU streaming

With the 1,024-write half-life, an optimization of the delta scan raised median last-logit prefill throughput from **175.6K to 189.0K bytes/s** and reduced median greedy decode latency from **472 to 447 microseconds** on the same three text checkpoints. The continuous score agreed to eight decimal places before and after the optimization. These are batch-one, single-thread FP32 results on a Ryzen 7 7800X3D. State figures exclude model weights, prompt storage, and temporary tensors. See the experiment notes for per-workload caveats and ablations.

## How the models work

| Component | What it does |
| --- | --- |
| Symbolic reflex table | Hashes an explicit integer key into one candidate slot per bank. Reads check the full tag. A write updates a match, uses an empty candidate, or evicts the least recently written candidate. |
| `reflex` | Mixes nearby tokens with a causal convolution and carries a learned diagonal recurrent state. |
| `delta` | Uses learned addresses and a local mixer. Each positive write updates a fixed-size address-by-value matrix by correcting the current value at its address. A sparse gate can produce exact zeros. Optional decay can count tokens or active writes, and `--delta-slow-half-life` gives the second group of value columns a longer half-life. [Two half-lives in one delta matrix](docs/experiments.md#two-half-lives-in-one-delta-matrix) |
| `attention` / `memory_attention` | Compare standard RoPE attention and attention that shares the delta model's learned memory features. Both support KV caching and a bounded causal window. |

The decoder supports streams up to **1,000,000 tokens**. Recurrent state and sliding-window caches stay bounded as streams grow. Full-attention cache storage grows with the prefix. Long synthetic recall and long byte prediction measure different abilities. The experiments cover a controlled grammar and a small byte-level corpus, so broader language-model quality and retrieval from natural text remain open.

## Commands and source

| Command | Purpose |
| --- | --- |
| `python -m saturn.benchmark --help` | Symbolic lookup versus full-attention retrieval on a fixed prefix |
| `python -m saturn.stream_benchmark --help` | Symbolic capacity and evictions over long streams |
| `python -m saturn.recall_benchmark --help` | Train associative memory with explicit read and write events |
| `python -m saturn.train --help` | Train byte-level or synthetic token models and save checkpoints |
| `python -m saturn.eval_recall --help` | Evaluate trained recall checkpoints on matched episodes |
| `python -m saturn.model_benchmark --help` | Measure streaming prefill, generation, state size, and continuous byte loss |

The decoder lives in [`saturn/model.py`](saturn/model.py), the delta scan in [`saturn/associative.py`](saturn/associative.py), and the symbolic table in [`saturn/memory.py`](saturn/memory.py). Checkpoints are generated locally with `--checkpoint-dir`. See [Apache License 2.0](LICENSE).
