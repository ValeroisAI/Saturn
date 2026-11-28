# Saturn

Saturn explores whether a sequence model can respond to several cues with bounded memory and less context-wide computation than full attention. The first experiment isolates one operation: retrieving the latest value associated with a key in a stream.

## Reflex memory

Each key selects one candidate slot per bank using a bank-specific hash. Reads compare the full stored tags and return the matching value or a miss. Writes update a matching tag, fill an empty candidate, or replace the oldest candidate by last write. A stream can interleave reads and writes. A read sees only writes that have already happened.

With \(B\) banks and \(S\) slots per bank, each read or write takes at most \(B\) probes, regardless of prefix length. Each slot contains a 64-bit key, value, and write timestamp. Total packed storage is \(24BS\) bytes. The prototype requires explicit integer keys and write events. Learned routing, paraphrase matching, and token prediction are open research questions.

Key placement is related to skewed-associative caches. Engram is related work on neural hash-indexed lookup for static embeddings. Saturn's experiment stores bindings produced by the current stream and replaces them as it fills. [Skewed-associative caches](https://doi.org/10.1145/165123.165152) · [Engram](https://arxiv.org/abs/2601.07372)

## Run the experiment

Use Python 3.10+ and PyTorch 2.2+.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m saturn.benchmark
python -m saturn.benchmark --workloads expanding --lengths 4096 --slots-per-bank 1024
python -m saturn.benchmark --lengths 4096 --banks 1 --slots-per-bank 1024
```

The benchmark generates random key–value writes with repeats. The reuse workload draws from up to 64 keys. The expanding workload adds new keys in seven of every eight writes and overwrites a previously observed key on the eighth. Each frozen prefix is queried for keys whose latest write is in the newest 10%, oldest 10%, or middle 80%, plus keys that were never written. Queries are sampled by group. A group can be empty, especially at long prefixes with high reuse.

The full-attention comparator uses PyTorch scaled dot-product attention (SDPA) with handcrafted binary key encodings, a recency score to break ties, and a sentinel for misses. An unbounded dictionary verifies its answers. Both readers receive prepared queries for timing. Prefix setup measures building the Python table or the vectorized SDPA cache from the same writes. These are different implementations of a synthetic retrieval operator. Timings include their runtime overhead and cover batch-one CPU queries on a frozen prefix.

## First measurements

Windows, Ryzen 7 7800X3D, PyTorch 2.13.0+cpu, one PyTorch thread. Each case uses seeds 7, 19, and 42 and seven timed repeats per seed after warmup. Latencies are medians across the three per-seed medians. Storage counts the packed slots or the two FP32 KV tensors and excludes application overhead.

| 4,096-write prefix, 1,024 slots | Saturn correct | SDPA correct | Saturn query | SDPA query | Saturn prefix setup | SDPA prefix setup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64-key reuse | 288/288 | 288/288 | 1.16 µs | 32.54 µs | 3.27 ms | 0.98 ms |
| 3,584-key expanding | 319/576 | 576/576 | 1.52 µs | 31.19 µs | 8.49 ms | 0.95 ms |

At this length, packed state was **24 KiB** for Saturn and **1,024.25 KiB** for SDPA. In the expanding case, Saturn recovered **144/144 recent**, **31/144 middle**, and **0/144 old** bindings. It also correctly missed all **144/144 unseen** keys. Expanding the table reduced evictions and improved long-range recall.

| Total slots, four banks | Packed state | Recent | Middle | Old |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 6 KiB | 99/144 | 1/144 | 0/144 |
| 1,024 | 24 KiB | 144/144 | 31/144 | 0/144 |
| 2,048 | 48 KiB | 144/144 | 84/144 | 9/144 |
| 4,096 | 96 KiB | 144/144 | 132/144 | 115/144 |
| 8,192 | 192 KiB | 144/144 | 143/144 | 144/144 |

With 1,024 slots, one bank recovered 116/144 recent expanding keys and four banks recovered 144/144. One bank also retained 4/144 old keys versus 0/144 with four banks. This is consistent with oldest-candidate eviction favoring recent writes when more candidates are available. The bank count trades extra hashes and probes for more placement choices.

## Next experiment

Train a small causal model that learns when to write and which key to query from token embeddings. Use matched token, parameter, and training budgets for full attention, Gated DeltaNet, and the Saturn variant. Report held-out language-model perplexity and multi-query recall by key age and working-set size, alongside prefill, decode, and measured memory. Compare under the same latency budget before making a model-quality claim. [Gated DeltaNet](https://arxiv.org/abs/2412.06464) · [Zoology](https://arxiv.org/abs/2312.04927)

Heimdall2's Bifrost results motivate testing exact distant recall separately. The fixed bank probes also give Mercury a concrete memory access pattern to simulate, including contention and write visibility. The current numbers come from CPU code. [Heimdall2](https://github.com/ValeroisAI/Heimdall2) · [Mercury banked SRAM](https://github.com/ValeroisAI/Mercury/blob/main/docs/verification/shared-sram-rtl.md)
