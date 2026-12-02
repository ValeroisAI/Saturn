# Experiment notes

[Back to Saturn](../README.md)

This log follows the experiments in roughly chronological order. Each result describes the model and evaluation available at that point.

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

## One-million-token context

Saturn caps a stream at **1,000,000 tokens**. The symbolic table and the trainable model have separate benchmarks.

```sh
python -m saturn.stream_benchmark --lengths 256000 1000000
python -m saturn.model_benchmark --lengths 4096 256000 1000000
```

The symbolic benchmark generates one explicit write per event and retains only a bounded set of evaluation probes. At a million writes, the four-bank, 1,024-slot table consumed **24 KiB** of packed state. Over three seeds, all 192 sampled hot bindings survived with 64 reused keys. When 87.5% of writes used distinct keys, 168/192 hot probes and 0/192 oldest probes survived, with zero false hits. Measured throughput includes generating the stream and recording probe candidates, about **785–802K writes/s** with reuse and **335–341K writes/s** under pressure.

The trainable model combines a causal depthwise convolution for nearby tokens with an input-dependent diagonal recurrent state. Each channel learns its own retention and read gate. The scan vectorizes short prefixes and combines chunk transitions with linear work. The model shares embeddings, feed-forwards, and the training objective with a RoPE full-attention baseline. The symbolic table is a separate prototype for exact recall.

Batch-one FP32 CPU inference on the Ryzen 7 7800X3D, one PyTorch thread, 512-token prefill chunks, two layers, width 64, and a 256-token vocabulary:

| Total tokens | Prefill tokens/s | Greedy decode median | Persistent state tensors |
| ---: | ---: | ---: | ---: |
| 4,096 | 205K | 310 µs | 2 KiB |
| 256,000 | 222K | 325 µs | 2 KiB |
| 1,000,000 | 222K | 321 µs | 2 KiB |

Each row times random-input prefill and 128 generated tokens on the randomly initialized model. Persistent state counts the tensors carried between chunks and excludes weights and transient activations. At one million tokens, replacing the general CPU convolution dispatch with an equivalent per-channel dot product for single-token input reduced the median from **456 µs to 321 µs**. The streaming equivalence test compares logits with full-prefix computation. The benchmark measures model execution at the context limit. Recall quality at that length remains open.

## First training comparison

```sh
python -m saturn.train --steps 600
python -m saturn.train --steps 150 --length 512 --batch-size 4 --eval-lengths 512 1024
python -m saturn.train --text Mercury/README.md --steps 400 --eval-lengths 128 512
```

Both models received the same generated sequences and token budgets at each of three seeds. On this CPU with four PyTorch threads, median training throughput at length 128 was **106K tokens/s for Saturn and 91K for full attention** over 614,400 tokens per run. At length 512 it was **144K and 86K**, respectively, over 307,200 tokens per run. The synthetic models have 104,320 and 103,552 parameters.

In the 128-token training run, both architectures solved **135/2,304** held-out value queries at length 128. The uniform guess rate is 1/16. During that run, the shared synthetic objective trained the easy token patterns much faster than it taught either model to bind keys to values. A useful recall comparison needs a baseline that demonstrably learns the task.

As a byte-level smoke test, we used Mercury's README at commit `e86d4e6`, with line endings normalized and the final 1,845 bytes held out. The three-seed median perplexities at lengths 128 and 512 were **10.56 and 11.55** for Saturn, and **10.80 and 19.79** for full attention. This single-document corpus measures the byte training path and is too small to establish a language-model quality difference. [Mercury README at the tested revision](https://github.com/ValeroisAI/Mercury/blob/e86d4e6f1689d71ed7838da8794b7c21f265a6c2/README.md)

## Learned associative memory

The controlled recall benchmark provides explicit write and query events. The models share learned address and value embeddings and a value classifier. Each held-out episode contains new random bindings among familiar key and value IDs. Queries follow the write prefix and exercise the latest binding after repeated writes.

```sh
python -m saturn.recall_benchmark
python -m saturn.recall_benchmark --architectures delta --stream-lengths 256000 1000000 --stream-bindings 16
python -m saturn.recall_benchmark --architectures delta --width 64 --value-width 16 --stream-lengths 256000 1000000 --stream-bindings 64
```

Full attention uses a learned recency bias. Sum memory adds each outer product to a fixed matrix. Delta memory corrects the error at the written address before adding the outer product. Chunked writes use a triangular solve. A test checks the result and gradients against sequential updates. This experiment studies an established delta rule with separately sized address and value features. [Parallelizing linear transformers with the delta rule](https://arxiv.org/abs/2406.06484)

At width 32, the three models have about 3,089 learned parameters. Each trained on 300 steps of 32 episodes with 16 initial keys and eight rewrites. Combined query accuracy over held-out episodes from three seeds:

| Initial keys | Rewrites | Full attention | Sum memory | Delta memory |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 4 | 100.00% | 78.42% | 100.00% |
| 16 | 8 | 99.99% | 78.94% | 99.81% |
| 32 | 16 | 99.98% | 78.35% | 94.74% |
| 64 | 32 | 99.88% | 73.55% | 64.40% |

Delta answered all **7,449/7,449** rewritten-key queries correctly in the 16-key case. The 64-key case exposes interference between bindings that share the same matrix. With one CPU thread and width 32, median training throughput was **17.5K episodes/s** for attention, **21.7K** for sum, and **14.3K** for delta. Increasing the delta block from 16 to 32 writes eliminated one triangular solve per training episode and raised delta throughput from **13.1K to 14.3K episodes/s** with identical query counts.

Changing the allocation from **32×32 to 64×16** keeps the FP32 state at **4 KiB** per stream and raises learned parameters from 3,089 to 4,625. The new shape scored **18,243/18,432 (98.97%)** in the 64-key, 32-rewrite case. The earlier square model scored **11,870/18,432 (64.40%)**.

The million-event test writes initial anchors once and then rewrites only hot keys. Query counts are aggregated across three seeds. State size is the storage carried through the stream.

| Active keys | Delta state shape | Old anchors | Hot keys | State bytes |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 32×32 | 12/12 | 36/36 | 4,096 |
| 64 | 32×32 | 0/48 | 110/144 | 4,096 |
| 64 | 64×16 | 34/48 | 142/144 | 4,096 |

This workload tests recall over a million explicit events after short-episode training. End-to-end token prediction with the same memory remains an open experiment.

## Learning when to write from tokens

The delta decoder now predicts the next token from a token sequence. It builds a write address from the previous token and a query address from the current one through a shared learned projection. A separate gate looks at the current token and the token two positions back. It gets its learning signal from next-token prediction. The model also keeps the causal depthwise convolution for nearby tokens. The full-attention comparison uses the same address, value, gate, and convolution features and a bounded learned position bias.

```sh
python -m saturn.train --architectures memory_attention delta --recall-bindings 16 --recall-rewrites 8 --recall-queries 8 --hide-query-answers --length 128 --eval-lengths 128 512 2048 --stream-eval-lengths 256000 1000000 --layers 1 --batch-size 16 --eval-batches 8 --steps 600 --query-loss-weight 0.9
python -m saturn.model_benchmark --architecture delta
```

The controlled token task serializes writes and queries, including visible marker tokens, into next-token examples. The earlier query answers can be replaced with a filler token so every prediction depends on the write prefix and prior inputs. The long-gap evaluation generates its filler incrementally in chunks of 512 and uses the trained streaming decoder. The filler vocabulary has four symbols. The experiment tests a fixed number of bindings across distance.

We trained one-layer, width-64 models for 1,228,800 tokens per seed. They have 45,633 and 45,634 parameters. Each row contains 3,072 held-out queries from three seeds with 16 original bindings and eight rewrite events.

| Context | Full attention correct | Delta correct |
| ---: | ---: | ---: |
| 128 | 2,906 | 3,057 |
| 512 | 2,908 | 3,061 |
| 2,048 | 2,863 | 3,058 |

At 2,048 tokens, the delta gate averaged **0.747** at write-value tokens and **0.031** elsewhere. For rewritten keys, delta answered **1,232/1,236** versus **1,027/1,236** for attention. Attention's linear position bias extrapolated poorly in a pilot run. The table uses the stronger comparison with a bounded bias. On this CPU with four threads, median training throughput was **205K tokens/s for delta** and **244K for attention**.

At 256,000 and 1,000,000 tokens the trained delta decoder answered **24/24** queries at each length across three single-stream trials with filler-only gaps. The model carried **4,864 bytes** of state. This includes its 4 KiB matrix and local token history. The long-gap results are limited to the synthetic grammar and four filler symbols.

Replacing about 1.56% of gap tokens with standalone key IDs cut recall to **9/24 at 256,000** tokens and **2/24 at 1,000,000**. Those keys never occurred as part of write records. The model trained without them in the gap. Add `--stream-key-noise 0.015625` to repeat the harder evaluation.

The separate two-layer execution benchmark stored **9.5 KiB** and processed about **142K prefill tokens/s** at the one-million-token limit on one CPU thread. A direct single-token delta update reduced the sampled greedy median from **410 µs to 394 µs**. The optimized block still matches the sequential update and produces the same logits across chunk boundaries within floating-point tolerance.

## Exact zero-write gating

The sparse delta gate stretches and clips the sigmoid to produce exact zeros and ones. It learns from next-token loss. Its CPU inference path skips the update when every rate is zero. For a single stream with few active writes, it packs the nonzero writes and keeps their original time positions for causal reads. The dense training path handles gradients through the gate. [Related stretch-and-clip gate formulation](https://arxiv.org/abs/1712.01312)

```sh
python -m saturn.train --architectures delta --write-gate sparse --recall-bindings 16 --recall-rewrites 8 --recall-queries 8 --hide-query-answers --length 128 --eval-lengths 128 512 --stream-eval-lengths 256000 1000000 --stream-key-noise 0.015625 --layers 1 --batch-size 16 --eval-batches 8 --steps 600 --query-loss-weight 0.9
```

`--recall-key-noise 0.125` injects standalone keys into the short training and evaluation gaps. `--stream-key-noise` controls the independent long-gap test. Three seeds, eight queries per stream in the initial ablation:

| Write gate | Standalone key probability during training | 128-token correct | 256K-token correct | 1M-token correct |
| --- | ---: | ---: | ---: | ---: |
| Sigmoid | 12.5% | 3,059/3,072 | 8/24 | 2/24 |
| Sparse | 0% | 3,059/3,072 | 24/24 | 24/24 |
| Sparse | 12.5% | 3,065/3,072 | 18/24 | 16/24 |

The sparse clean-trained model used nonzero rates for all real writes and for about 2.5% of other positions in held-out 512-token episodes. The noisy-training run learned a different gate pattern and varied across seeds. Short accuracy alone did not predict million-token recall.

With `--stream-eval-repeats 4`, the clean-trained sparse model answered **96/96** queries across twelve million-token streams with roughly 15,600 standalone distractor keys per stream. This included **41/41** queries from the earlier half of writes and **40/40** queries whose bindings had been rewritten. Persistent state remained **4,864 bytes** per stream. Median timed filler and query latency was **1.85 s** on the CPU.

A controlled CPU run on a one-layer, width-64 model used identical weights and a 512-token chunk with all rates zero. Skipping the update reduced chunk time from **2.31 ms to 1.08 ms** over seven repeats. With 16 nonzero writes per 512 tokens, the isolated memory update went from **1.22 ms to 0.15 ms** by packing the active positions. Both optimizations match the dense path within floating-point tolerance.

## WikiText-2 byte prediction

The text runner accepts a separate validation file and records both split hashes. The trial uses the official `wikitext-2-raw-v1` train and validation splits from revision `b08601e04326c79dfdd32d625aee71d232d685c3`, reconstructed from the Parquet text column with LF line endings. Validation has 1,145,547 bytes and training has 10,927,796. [Pinned WikiText-2 source](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)

```sh
python -m saturn.train --text train.txt --eval-text validation.txt --length 256 --eval-lengths 256 1024 --layers 2 --batch-size 8 --eval-batches 16 --steps 500 --architectures attention reflex memory_attention delta --write-gate sparse
```

Each model saw 1,024,000 training bytes per seed at context 256, with three seeds and a matched stream of random training windows. The table reports median bits per byte on validation windows and median CPU training throughput on four threads.

| Model | Parameters | 256-token validation | 1,024-token validation | Training bytes/s |
| --- | ---: | ---: | ---: | ---: |
| RoPE full attention | 116,480 | 2.996 | 4.067 | 104K |
| Diagonal reflex | 117,248 | 2.643 | 2.663 | 136K |
| Full attention with shared memory features | 96,516 | 2.567 | 2.535 | 125K |
| Delta, sigmoid gate | 96,514 | 2.612 | 2.634 | 92K |
| Delta, sparse gate | 96,514 | 2.606 | 2.634 | 92K |

The full-attention model with shared memory features had the lowest validation loss and trained faster than delta in this budget. Sparse and sigmoid delta had the same median loss at length 1,024 to three decimals. The first-layer sparse gate remained active at 46–98% of validation positions across the three seeds. Real text shows much denser writes than the controlled recall task.

## Cached attention versus fixed-state generation

Training can save model-only checkpoints with `--checkpoint-dir`. The benchmark can load them with `--checkpoint` and use the same held-out byte prompt for each model. Both attention variants reserve a KV cache once and append new keys and values in that buffer. The tests compare cached logits with full forward, including multi-token appends and retries after an interrupted layer.

```sh
python -m saturn.train --text train.txt --eval-text validation.txt --length 256 --eval-lengths 256 1024 --seeds 7 --steps 500 --architectures attention memory_attention delta --write-gate sparse --checkpoint-dir models
python -m saturn.model_benchmark --checkpoint models/memory_attention-seed7.pt --input-text validation.txt --lengths 512 4096 16384 32768
python -m saturn.model_benchmark --checkpoint models/delta-seed7.pt --input-text validation.txt --lengths 512 4096 16384 32768
```

The two-layer models were trained on the WikiText-2 splits above. The CPU benchmark uses FP32, batch one, one PyTorch thread, and the same validation prefix at each length. It times 128 greedy steps after prefill. Cached attention prefills in one SDPA call and Saturn streams in 512-token chunks. The table takes the median of three runs with all prefill logits returned.

| Total tokens | Model | Prefill tokens/s | Decode median | Persistent state |
| ---: | --- | ---: | ---: | ---: |
| 512 | RoPE attention | 94K | 374 µs | 512 KiB |
| 512 | Shared-feature attention | 128K | 483 µs | 522 KiB |
| 512 | Delta | 123K | 443 µs | 9.5 KiB |
| 4,096 | Shared-feature attention | 55K | 561 µs | 4.06 MiB |
| 4,096 | Delta | 135K | 440 µs | 9.5 KiB |
| 32,768 | RoPE attention | 4.9K | 1,364 µs | 32 MiB |
| 32,768 | Shared-feature attention | 9.3K | 1,317 µs | 32.50 MiB |
| 32,768 | Shared-feature attention, compact values | 9.4K | 1,361 µs | 20.25 MiB |
| 32,768 | Delta | 138K | 445 µs | 9.5 KiB |

`--compact-values` omits the padding used to align key and value widths for SDPA from persistent storage. It saves memory and can select a slower decode backend. Cache size includes the 128 reserved generation positions and local history. It excludes weights, prompt tokens, and transient tensors.

The trained delta model also processed a validation-text prefix up to **1,000,000 total tokens** at **139K prefill tokens/s**, with **446 µs** median greedy latency and **9.5 KiB** state. This run measures execution. The long synthetic recall tests provide the distance-specific quality evidence.

Both cache paths accept `last_only=True` to project just the final token when a caller wants to generate. The CLI exposes it as `--last-logit-only`. With an 8,192-token vocabulary and a one-layer model, this reduced 4,032-token prefill from **50.8 ms to 14.2 ms** in five CPU trials. The final logits and subsequent decoding match the full projection within floating-point tolerance.

## CPU delta training scan

The scan batches the key/key and query/key products for all local blocks, then carries state through the triangular solves in order. It trims the zero-padded tail before projecting to logits. This trades a temporary block-local score tensor for fewer matrix operations and autograd nodes. Tests compare values and gradients with the per-block implementation for single-token, aligned, and partial blocks.

In a 20-iteration CPU profile, batched matrix multiplication calls fell from **5,920 to 2,560**, with another **640** fused matrix multiply-add calls. Self CPU time in the profile went from **516 ms to 401 ms**. On WikiText-2 at training context 256, batch eight, two layers, and 300 updates per seed, medians across three seeds rose from **93,292 to 110,913 bytes/s**. Validation bits per byte at lengths 256 and 1,024 matched within about one millionth.

## Longer training contexts at the same byte budget

The context sweep uses 300 updates of 2,048 bytes per model and seed. It compares batches of eight at length 256 with batches of two at length 1,024. All validation cases sample 64 windows per length per seed using `--eval-batch-size 8 --eval-batches 8`. The sampled training windows differ between runs.

```sh
python -m saturn.train --text train.txt --eval-text validation.txt --architectures memory_attention delta --write-gate sparse --length 1024 --batch-size 2 --eval-batch-size 8 --eval-lengths 256 1024 2048 --eval-batches 8 --steps 300
```

| Train length | Model | Validation 256 | Validation 1,024 | Validation 2,048 | Training bytes/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 256 | Shared-feature attention | 2.7516 | 2.7255 | 2.6926 | 126,114 |
| 256 | Sparse delta | 2.7947 | 2.8189 | 2.7936 | 112,348 |
| 1,024 | Shared-feature attention | 2.8331 | 2.6879 | 2.5882 | 70,702 |
| 1,024 | Sparse delta | 2.8602 | 2.8714 | 2.8486 | 73,995 |

All validation values are median bits per byte over three seeds. At 1,024-token training length, delta throughput overtook attention and delta validation loss increased. A longer training window under this small budget widened the quality gap on longer validation windows.

## Address/value shape at a fixed state budget

The one-layer token decoder was trained on 24 bindings, 12 rewrites, and 12 queries per episode, for 921,600 tokens per seed. The delta shapes all use a 4 KiB FP32 matrix plus 768 bytes of local state. The 32×32 and 64×16 variants each have 45,633 parameters. The 128×8 variant has 48,705. Checkpoints were evaluated on paired held-out episodes with twelve queries and half as many rewrites as initial keys.

```sh
python -m saturn.train --architectures delta memory_attention --write-gate sparse --recall-bindings 24 --recall-rewrites 12 --recall-queries 12 --hide-query-answers --length 192 --eval-lengths 192 512 --layers 1 --steps 600 --query-loss-weight 0.9 --checkpoint-dir recall-models
python -m saturn.eval_recall --checkpoints recall-models/delta-seed7.pt recall-models/memory_attention-seed7.pt --bindings 16 32 48 64 --lengths 512 2048 --queries 12 --rewrites-per-key 0.5 --eval-batch-size 8 --eval-batches 8
```

| Active keys | Full attention | Delta 32×32 | Delta 64×16 | Delta 128×8 |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 2,145 | 2,292 | 2,300 | 1,574 |
| 32 | 2,196 | 2,081 | 2,241 | 1,531 |
| 48 | 2,219 | 1,730 | 2,062 | 1,457 |
| 64 | 2,203 | 1,488 | 1,802 | 1,332 |

Counts are out of 2,304 queries over three seeds at 2,048 tokens. At 64 keys, 64×16 recalled 594/996 earlier bindings and 925/963 rewritten bindings. The full-attention comparator recalled 996/996 and 862/963 in those groups. The median effective rank of projected key vectors rose from 29.7 to 40.3 to 45.6 across the delta widths. At 128×8, one training seed closed the write gate on all actual write tokens and answered 39/768 queries in the 16-key case.

Adding `--stream-lengths 1000000 --stream-key-noise 0.015625` measures the same checkpoints over a noisy filler gap. With 32 active keys, the three delta shapes remembered **33/36, 24/36, and 15/36** queries in size order. At 64 keys the counts were **19/36, 26/36, and 14/36**. Each model used **4,864 bytes** of streaming state. Recall rates depended on the training seed.

In the separate two-layer WikiText-2 run with 614,400 training bytes per seed, the 32×32, 64×16, and 128×8 models reached **2.7802, 2.7936, and 2.7890 bits/byte** at validation length 2,048. Median CPU rates were **109K, 109K, and 98K bytes/s**.

### Starting the sparse gate farther from the clip boundary

An experimental straight-through backward rule kept the clipped forward rates and passed the gradient of the stretched sigmoid through the clip. The failed 128×8 training seed still used zero rates at writes and scored 41/768 in the 16-key case. [Straight-through estimators](https://arxiv.org/abs/1308.3432)

Setting `--write-gate-bias -1` when training the 128×8 model opened every labeled write position in all three runs. At 2,048 tokens, it answered **2,302/2,304** with 16 keys and **1,909/2,304** with 64 keys. This compares with 1,574/2,304 and 1,332/2,304 for the same shape with bias −2. In the noisy 64-key million-token streams, it scored **29/36**, up from 14/36. The model learns the bias from the token objective and carries the same 4,864 bytes of state.

The same initialization gave **2.7906 bits/byte** at validation length 2,048 on WikiText-2. The 128×8 run with bias −2 gave 2.7890, and the 32×32 model gave 2.7802. The warm bias improved controlled recall in this sweep. The text runs did not show a corresponding quality gain.

## Training with separated address vectors

An optional penalty averages the squared dot products between distinct first-layer token addresses. These addresses use the same normalization and projection as the memory. The penalty covers the vocabulary without write labels and uses the smaller Gram matrix via the identity \(\|AA^\top\|_F^2 = \|A^\top A\|_F^2\). The inference model uses its existing parameters and state shape. [Finite normalized tight frames](https://doi.org/10.1023/A:1021323312367)

```sh
python -m saturn.train --architectures delta --write-gate sparse --write-gate-bias -1 --address-width 128 --value-width 8 --recall-bindings 24 --recall-rewrites 12 --recall-queries 12 --hide-query-answers --length 192 --eval-lengths 192 512 --layers 1 --steps 600 --query-loss-weight 0.9 --address-separation-weight 20 --checkpoint-dir separated-models
```

The 128×8 shape, training budget, and paired held-out settings match the earlier sweep. Counts are correct answers out of 2,304 at length 2,048 across three seeds.

| Active keys | Weight 0 | Weight 2 | Weight 20 |
| ---: | ---: | ---: | ---: |
| 16 | 2,302 | 2,304 | 2,302 |
| 32 | 2,240 | 2,273 | 2,294 |
| 48 | 2,101 | 2,188 | 2,230 |
| 64 | 1,909 | 2,023 | 2,118 |

At 64 keys, weight 20 improved earlier-binding recall from **672/996 to 835/996**. Median vocabulary-wide squared overlap fell from **0.01747 to 0.00500**, and training throughput went from **171K to 165K tokens/s**. The tests compare the Gram calculation and its gradient with the explicit pairwise calculation.

In the noisy million-token test, weight 20 raised recall from **29/36 to 36/36** at 32 keys and from **29/36 to 34/36** at 64 keys. At 64 keys, earlier-binding recall was **19/21**. Each stream used **4,864 bytes** of state.

On WikiText-2, the two-layer byte models reached **2.7906** and **2.7914 bits/byte** at validation length 2,048, for weights 0 and 20 respectively. Median training throughput was **100K** and **97K bytes/s**. Median overlap dropped from **0.33758 to 0.01205** on this corpus and validation loss was similar across the three-seed results.

## Larger working sets and unmarked key/value pairs

The larger-working-set run doubles each training episode from 24 to 48 initial keys, from 12 to 24 rewrites, and from 12 to 24 queries. It uses 384-token sequences and batch four. The 24-key run uses 192-token sequences and batch eight. Both use 600 updates, each with 1,536 tokens, 288 writes, and 96 query targets. All models use a 128×8 address/value shape. The full-attention comparison uses the same token feature widths and training episodes as the 48-key delta run.

| Model training | Accuracy at 16 keys | At 32 keys | At 48 keys | At 64 keys |
| --- | ---: | ---: | ---: | ---: |
| Delta, 24 keys, weight 20 | 2,302 | 2,294 | 2,230 | 2,118 |
| Delta, 48 keys, weight 0 | 2,304 | 2,298 | 2,273 | 2,202 |
| Delta, 48 keys, weight 20 | 2,304 | 2,302 | 2,286 | 2,263 |
| Shared-feature attention, 48 keys | 2,131 | 2,157 | 2,199 | 2,196 |

Counts are correct answers out of 2,304 on paired held-out 2,048-token episodes. At 64 keys, the 48-key delta model with separation answered **959/996** questions about earlier bindings. Attention answered **996/996**. CPU training medians were **143K tokens/s** for delta with separation and **156K** for shared-feature attention.

At one million tokens with standalone key distractors, delta trained with separation scored **34/36** after 24-key training and **36/36** after 48-key training. Replacing slots with unmarked adjacent key/value pairs produced **1/36** and **0/36**. This stress test used 7,788 decoy pairs per stream in the paired trials. A pair replaces two consecutive filler tokens and carries no write marker. The ground-truth bindings, query targets, and context length are held fixed.

Training on unmarked pairs in 12.5% of gap pair slots raised 64-key recall in the paired million-token test from **0/72 to 62/72**. Clean 2,048-token recall was **2,254/2,304**. The trained gap pairs carried random key and value IDs, and the language-model targets stayed aligned with the new inputs.

On a separate gate diagnostic with 530 decoy values, the clean-trained models assigned positive rates to every decoy value. The pair-trained models assigned positive rates to 1.7–11.9% of these positions, with mean rates from 0.0011 to 0.0035. A development sweep at 262,144 tokens selected an experimental 0.05 inference cutoff and gave **65/72** on the million-token test with 1.56% pair slots replaced. At 12.5% replacement, both the cutoff and the regular decoder scored **7/72**.

```sh
python -m saturn.train --architectures delta --write-gate sparse --write-gate-bias -1 --address-separation-weight 20 --address-width 128 --value-width 8 --recall-bindings 48 --recall-rewrites 24 --recall-queries 24 --hide-query-answers --recall-pair-noise 0.125 --length 384 --eval-lengths 384 512 --layers 1 --batch-size 4 --eval-batch-size 8 --eval-batches 8 --steps 600 --query-loss-weight 0.9 --checkpoint-dir pair-models
python -m saturn.eval_recall --checkpoints pair-models/delta-seed7.pt pair-models/delta-seed19.pt pair-models/delta-seed42.pt --bindings 64 --lengths 2048 --queries 12 --rewrites-per-key 0.5 --pair-noise 0.015625 --stream-lengths 1000000 --stream-pair-noise 0.015625 --stream-eval-repeats 2
```

## Separate content and context write gates

`--write-gate-combine product` maps the content token and the token two steps back to two rates, then multiplies those rates. The sparse delta variant clips each factor to [0, 1] before multiplication. Either factor can stop a write. The two factors share one trainable bias initialized to match the additive gate's effective starting rate. Both variants use 48,705 trainable parameters and a 4 KiB recurrent matrix. Shared-feature attention can use the two factors as an additive log-score bias.

For comparison, run the pair-training recipe above with `--write-gate-combine product` and a distinct checkpoint directory. Both variants use the same address and payload dimensions, token budget, and distractor probability. The tests cover matched initialization, closure by either factor, and cached and recurrent stream equivalence.

| Held-out test, 64 keys | Additive | Product |
| --- | ---: | ---: |
| 2,048 tokens, clean | 2,254/2,304 | 2,270/2,304 |
| 1M tokens, 1.56% pair slots | 62/72 | 61/72 |
| 1M tokens, 12.5% pair slots | 7/72 | 40/72 |

In a first-layer diagnostic over all combinations of consecutive decoy values, the median across seeds of the average effective rate at the second value dropped from **0.0796 to 0.0027**. Genuine writes had a positive rate across all 16 value IDs. In the dense million-token evaluation, earlier-binding recall rose from **5/36 to 20/36**. The decoder carried 4,864 bytes of state.

The dense million-token gap took a median **2.37 s** with the additive gate and **3.56 s** with the product gate. A 65,536-token gate trace showed that 126–128 of 128 chunks qualified for the current packed path in the additive runs, versus 0–4 with the product. Smaller write rates still count as active. The packed path currently permits up to 32 nonzero writes per 512-token chunk.

On WikiText-2, the two-layer models gave **2.7914** and **2.7890 bits/byte** at validation length 2,048, and median training throughput was **98K** and **95K bytes/s**, for the additive and product gates respectively. In one same-prompt run at one million text tokens, prefill rates were **150K** and **145K tokens/s**. Both carried **9.5 KiB** of state.

## Grouped sparse writes

The batch-one CPU path packs active writes into time-ordered groups of at most the scan block size. Each group's physical window ends before the next group's first write. The packed reader keeps the original causal positions, and the next group starts from the previous group's final state. The grouped route is used up to 37.5% active writes, with the short one-group path and the dense scan handling the other cases.

On a 512-token memory update with the 128×8 shape, the old route and grouped route took **797 µs and 305 µs** at 48 active writes and **833 µs and 593 µs** at 152 active writes. At 192 writes, grouped execution was faster in separate probes of all three previously tested state shapes. At 256 active writes the dense route was faster in the 128×8 probe.

Using the saved product-gate checkpoints, the median million-token dense-gap time fell from **3.57 s to 2.60 s** over six paired CPU trials. Recall was **40/72** in both passes, with identical scores in every episode. On an 8,192-token dense-pair prefix from a saved checkpoint, the maximum absolute logit difference was **3.34e-6**. The two-layer WikiText-2 checkpoint ran at **149K** and **147K prefill tokens/s** in the corresponding two-run median at one million tokens, with **9.5 KiB** of persistent state.

## Penalizing memory drift during training

The optional `--memory-drift-weight` measures mean squared change in the memory matrix across the synthetic distractor gap, divided per stream and layer by one plus the detached squared prefix norm. A weight of zero measures drift without applying a penalty. The initial implementation processed the write prefix, distractor gap, and query suffix with three differentiable stream calls.

The product-gate model used the 48-key pair-training recipe with address separation weight 20. The dense held-out streams contained unmarked key/value pairs in 12.5% of gap slots.

| Drift weight | Median relative drift at 512 tokens | Clean 2,048-token recall | Dense 1M-token recall |
| ---: | ---: | ---: | ---: |
| 0 | 0.00498706 | 2,284/2,304 | 26/72 |
| 0.3 | 0.00056504 | 2,270/2,304 | 64/72 |
| 3 | 0.00000038 | 857/2,304 | 24/72 |

Weight 0.3 increased earlier-binding recall from **11/36 to 30/36** at a million tokens. At weight 3, two seeds lost almost all prefix memory energy in a separate fixed-batch diagnostic and answered near chance. Median segmented training throughput was **97.7K tokens/s** at weight zero and **97.2K** at weight 0.3. The one-pass product-gate run reached 138K tokens/s in the earlier measurement. All streaming models use 4,864 bytes of state.

With the same paired episodes and 12.5% pair slots, the control and weight 0.3 scored **51/72 and 63/72** at 262,144 tokens, then **39/72 and 62/72** at 524,288 tokens. At one million tokens and 25% pair slots, they scored **6/72 and 59/72**.

### Single-pass memory snapshots

The current training path runs the whole episode through each layer once. The delta scan captures two memory matrices using the relevant prefix of the triangular solve. Block boundaries reuse the carried state. Tests compare boundary and padded-tail snapshots against prefix scans and compare all parameter gradients against the three-call implementation.

Both implementations used the same 600-step CPU recipe, four threads and training seeds 7, 19 and 42. Each million-token column uses two shared evaluation episodes per trained checkpoint.

| Drift implementation (weight 0.3) | Median train tokens/s | Clean 2,048-token recall | 1M recall (12.5% pairs) | 1M recall (25% pairs) |
| --- | ---: | ---: | ---: | ---: |
| Three stream calls | 97,192 | 2,270/2,304 | 64/72 | 59/72 |
| Single-pass snapshots | 136,665 | 2,267/2,304 | 58/72 | 54/72 |

Training throughput increased by 41%. Stream state remains 4,864 bytes. New training runs scored lower on both dense million-token checks. These results cover two held-out episodes per density.

### Penalizing distractor writes

In short diagnostic streams with 25% pair slots, individual gap tokens triggered first-layer write rates as high as 0.336. The optional `--gap-write-rate-weight` adds the mean first-layer write rate over the synthetic gap to the loss, with the two preceding tokens available to the gate. Explicit writes and query tokens are outside the penalty. Inference needs no gap boundaries or write labels.

The three CPU seeds used the same recipe as the single-pass test with memory drift weight 0.3 and 12.5% pair slots in training. The holdout used 64 keys, 32 rewrites and 12 questions, with 25% pair slots in both the short and million-token tests.

| Gap write weight | Median train tokens/s | Median relative drift at 512 tokens | Dense 2,048-token recall | Dense 1M-token recall |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 136,665 | 0.0005531 | 2,229/2,304 | 54/72 |
| 0.3 | 129,607 | 0.0002963 | 2,254/2,304 | 57/72 |
| 1 | 129,324 | 0.0000981 | 2,250/2,304 | 65/72 |

At weight 1, median write rate on marked writes at 512 tokens was 0.791, compared with 0.776 for weight zero. The million-token result spans two shared episodes per trained checkpoint. The penalty stays off by default and is available for structured delta training on the synthetic grammar.

### Structured distractor stress tests

A 65,536-token probe repeating one unmarked key/value pair scored 66/72 without the gap penalty and 69/72 at weight 1. Median relative memory drift was 0.01335 and 0.01589 respectively.

The recall sweep accepts `--stream-pair-cycle 0:10 19:11 14:12 4:15 50:9 32:8 3:3 53:5` to repeat eight pairs with the same phase over chunk boundaries. Keys and values use zero-based indices. `--stream-measure-drift` scores the relative change from the end of the write prefix to the end of the gap, reusing the training loss normalization. For a comparison at the same density, use `--stream-pair-noise 1` in place of the cycle. Both runs used 64 keys, 32 rewrites, 12 queries and two common episodes per checkpoint (`--seed 301 --stream-eval-repeats 2`).

| Gap at 1M tokens | Weight 0 recall | Weight 1 recall | Median relative drift, weights 0 and 1 |
| --- | ---: | ---: | ---: |
| Eight-pair cycle | 66/72 | 61/72 | 0.329 and 0.255 |
| Independently sampled pairs in every slot | 11/72 | 4/72 | 0.992 and 0.992 |

The cycle was chosen from 100,000 sampled cycles per token type to maximize mean first-layer gate activity across the unpenalized checkpoints. A separate 25%-density probe tested unmarked three-token sequences consisting of context key 17, a rotating address key and value index 5. The value uses the context key two tokens back to open the write gate and the intervening key as the memory address. The three checkpoints of each variant scored 3/72 at 65,536 tokens. This exposes a failure mode missed by alternating key and value tokens.

### Separating the WRITE context

A pilot mixed triple distractors into half of the pair-training examples. It raised triple-gap recall at one million tokens from 3/72 to 46/72, but random-pair recall at 25% density fell from 65/72 to 1/72. The mean first-layer write rate on a value token preceded by another value two tokens back grew from 0.0012 to 0.038 across the three seeds. A separate pilot penalizing the maximum unmarked value write rate closed marked writes as well and scored near chance.

`--write-context-margin-weight 0.1` applies the sparsity target to the context factor. The first-layer logit for the WRITE marker is pushed above +2.5, and the largest logit for any other grammar token is pushed below −2.5. These margins reach the exact endpoints of the sparse sigmoid. The learned content factor still controls the strength of each legitimate write. The option applies to structured recall with a sparse product delta gate. The forward and streaming code paths use the existing learned gate.

Three training seeds used the same 600-step recipe with memory drift weight 0.3 and gap write rate weight 1. Retraining through the CLI reproduced every checkpoint tensor from the pilot.

| One-million-token gap | Gap write penalty only | With context margin |
| --- | ---: | ---: |
| Random unmarked pairs in every slot | 4/72 | 69/72 |
| Fixed-context triples in 25% of slots | 3/72 | 69/72 |

All six margin trials per gap had zero relative matrix drift. For the dense random-pair stream on one CPU thread, median gap and query time fell from 3.562 s to 2.033 s. The trained gate lets the sparse scan skip writes across the gap. Both variants kept 4,864 bytes of stream state. Median training throughput was 125,494 tokens/s with the margin, compared with 129,324 tokens/s for the gap write penalty alone. The remaining three dense-pair errors were on earlier, original bindings.

### Higher binding and rewrite loads

Both recipes used 64 bindings, 48 queries, length 768, batch four and 300 steps. Each run saw 921,600 training tokens and 57,600 supervised queries. Training with 128 rewrites instead of 32 raised short-context recall at a test load of 256 rewrites from 3,331/3,456 to 3,371/3,456. Earlier-binding recall changed from 214/252 to 222/252. At one million tokens, with 256 rewrites and an unmarked random pair in every gap slot, both recipes answered 142/144 and had zero relative gap drift.

The synthetic sampler now groups rewrites by address and computes value offsets with cumulative sums. RNG states and all episode tensors matched the sequential implementation in 70 paired checks. At batch four, 64 bindings and 128 rewrites, median episode generation fell from 2.39 ms to 0.171 ms. The matched higher-load training recipe rose from 145,185 to 161,583 tokens/s with identical parameters for each of the three trained checkpoints.

### Input-dependent local mixing on WikiText-2

`--local-mixer gated` splits the causal tap weights into a recent band and an older band. A sigmoid of the current normalized feature chooses the blend per channel. Zero-initialized gate parameters recover the static convolution, with the same lookback and the same initial shared parameters. The four-tap CPU path uses shifted elementwise products instead of a grouped convolution. In a batch-eight, length-256 microbenchmark, local forward and backward time fell from 1.47 ms to 0.79 ms.

Each two-layer sparse delta model saw 1,024,000 training bytes per seed. The short-context score uses paired sampled windows from the official WikiText-2 validation split. The long score carries state through the first one million predictions in the same validation file with 512-token chunks. Values are medians over three seeds.

| Local mixer | Parameters | 2,048-byte window bits/byte | Continuous 1M bits/byte | CPU training bytes/s |
| --- | ---: | ---: | ---: | ---: |
| Static, four taps | 96,514 | 2.6069 | 2.65574 | 109,762 |
| Gated, four taps | 96,770 | 2.6039 | 2.65605 | 108,358 |
| Static, eight taps | 97,026 | 2.6715 | — | 108,602 |
| Gated, eight taps | 97,282 | 2.6694 | — | 97,321 |

The four-tap blend improved sampled-window loss slightly. The continuous scores were nearly equal, with gains in one seed and higher loss in two. Replacing the learned input-dependent gate with its bias in the trained gated checkpoints increased sampled-window loss by a median of 0.014 bits/byte. This isolates the effect of the input dependence within those models.

In the separate batch-one generation sweep at one million total tokens, static and gated four-tap models prefetched 171.6K and 172.9K bytes/s. Median greedy decode latency was 419 µs and 466 µs respectively. Both carried 9,728 bytes of state. A single-token kernel that looked faster in isolation added about 6 µs per decode step in a paired same-checkpoint test and was discarded.

The benchmark can score next bytes directly on a contiguous file. The file must include the target byte immediately after the last input.

```sh
python -m saturn.model_benchmark --checkpoint gated-models/delta-seed19.pt --input-text validation.txt --teacher-forced --lengths 2048 1000000 --chunk 512
```

### Fixed-window attention at a comparable state budget

`--attention-window 14` limits each attention query to itself and the preceding 13 projected slots. Training packs overlapping query blocks and key spans. Streaming retains only the projected tail between chunks. With `--compact-values`, the cache stores the actual value width and pads only for attention kernels that benefit from equal head dimensions. A failed append leaves the previous cache available for retry.

The shared-feature attention variants used the same two-layer width, byte splits, 1,024,000 training bytes per seed and three seeds as the four-tap delta comparator. The following CPU results are medians. Training used four threads. Continuous scoring and generation used one thread and 512-token chunks.

| Mixer | State bytes | 2,048-byte window bits/byte | Continuous 1M bits/byte | Train bytes/s | Prefill bytes/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Delta, four taps | 9,728 | 2.6069 | 2.65574 | 109,762 | 170,519 |
| Attention, 14 slots | 9,960 | 2.6079 | 2.60055 | 125,970 | 204,535 |
| Attention, 16 slots | 11,256 | 2.6089 | 2.60322 | 127,180 | 207,747 |
| Attention, 64 slots | 42,360 | 2.5935 | 2.59598 | 119,763 | 184,145 |

The 14-slot window stayed within 2.4% of the delta state budget and had lower continuous loss. Its original median greedy decode time was 553 µs, compared with 437 µs for delta. Padding only the transient CPU values for a single query reduced time from 545 µs to 503 µs in a paired check on one 14-slot checkpoint.

```sh
python -m saturn.train --text train.txt --eval-text validation.txt --architectures memory_attention --attention-window 14 --length 256 --eval-lengths 256 1024 2048 --batch-size 8 --eval-batches 16 --steps 500 --checkpoint-dir window-14
python -m saturn.model_benchmark --checkpoint window-14/memory_attention-seed19.pt --input-text validation.txt --teacher-forced --compact-values --lengths 1000000
```

### Diagnosing continuous delta loss

We rescored the same one-million-byte prefix with the three four-tap delta checkpoints, zeroing only the recurrent matrices at fixed boundaries. Convolution history crossed each boundary. Median loss went from 2.65574 bits/byte with uninterrupted matrices to 2.60663 with 4,096-byte resets and 2.58661 with 256-byte resets. Every seed improved with both reset intervals. This ablation measures sensitivity to accumulated state on byte prediction.

### Last-logit prefill

When generation needs only the last logit in a chunk, the final layer now applies its feed-forward network at that position after completing the mixer and state update. In a paired CPU run over the same validation prefix to one million total tokens, delta prefill rose from 170,949 to 197,996 bytes/s. The 14-slot window rose from 203,656 to 243,380 bytes/s. Repeated 131,072-token runs showed the same direction. The tests check the last logits and subsequent chunks against the all-logit path.

### Fixed delta half-life

`--delta-half-life 64` ages the previous matrix before each write or read. The scan divides the state and payloads by the cumulative decay within each block, reuses the delta triangular solve, and rescales reads and carried state. A partial block uses its actual length when carrying the matrix. In an idle span the old state and its reads decay directly. Tests compare outputs, intermediate states and gradients with one-token updates.

A sweep on the first 131,072 validation bytes selected 64 tokens from 16, 32, 64, 128, 256, 512 and 1,024. On the first continuous one million bytes, a frozen-checkpoint override reduced median loss from 2.65574 to 2.58332 bits/byte. The median on positions after the tuning prefix was 2.57875. Three models trained with the half-life reached 2.58420 bits/byte on one million bytes and trained at a median 107,372 bytes/s. Both decay trials carried 9,728 bytes of stream state.

In the paired one-million-token synthetic test with 64 bindings, 256 rewrites and dense random pairs, adding the 64-token half-life to the recall checkpoints reduced accuracy from 142/144 to 11/144. With a closed write gate, fixed per-token decay still removes the stored bindings over the long idle gap.

```sh
python -m saturn.model_benchmark --checkpoint delta-models/delta-seed19.pt --input-text validation.txt --teacher-forced --delta-half-life 64 --lengths 1000000
```

### Decay on active writes

With `--delta-decay writes`, each token with a positive write gate contributes one event to the half-life. Idle tokens leave the matrix intact. The sparse CPU scan can still pack active writes into bounded groups. It rescales reads by the number of causal events, including an event at the current token. The dense and sparse results are tested against ordered updates.

The frozen text evaluations use the same three WikiText-2 checkpoints. The paired synthetic evaluations use three separate recall checkpoints and 144 total queries at one million tokens. All write-based settings had zero matrix drift across the idle gap.

| Decay rule | Half-life | Continuous 1M bits/byte | Dense 1M recall |
| --- | ---: | ---: | ---: |
| Disabled | — | 2.65574 | 142/144 |
| Every token | 64 | 2.58332 | 11/144 |
| Active writes | 64 | 2.58334 | 122/144 |
| Active writes | 128 | 2.58430 | 135/144 |
| Active writes | 256 | 2.58652 | 139/144 |
| Active writes | 512 | 2.59049 | 141/144 |
| Active writes | 1,024 | 2.59649 | 142/144 |

Training with a 64-write half-life yielded 2.58111 bits/byte on one million validation bytes and a median 105,425 training bytes/s. Retraining the synthetic recipe at that setting yielded 124/144. This exposes the accuracy cost of forgetting during a dense prefix, even when the later gap preserves the matrix.

Three additional shared episodes per recall checkpoint yielded 211/216 without decay and 212/216 at a half-life of 1,024 writes. The latter retained 9,728 bytes of state in the two-layer text models and scored a median 2.59188 bits/byte on the portion after the tuning prefix.

On the seed-19 text checkpoint, enabling the 1,024-write half-life reduced last-logit prefill from 197,120 to 178,266 bytes/s and increased median decode time from 432 to 476 µs at one million total tokens. The generation sweep used one CPU thread and the same validation file for both conditions.

```sh
python -m saturn.model_benchmark --checkpoint delta-models/delta-seed19.pt --input-text validation.txt --teacher-forced --delta-half-life 1024 --delta-decay writes --lengths 1000000
```

### Reducing the cost of decay

When the span contains at most 32 half-lives, the scan normalizes the payloads once for the span and reuses the ordinary blocked delta solve. Matrix carry, reads and snapshots return to physical scale at the relevant positions. Longer spans use block-local normalization to bound the inverse decay. A batch-one sparse decode can also reuse the confirmed write-gate result.

In a 512-token scan microbenchmark, the span normalization reduced CPU time from 794 to 690 µs. In paired one-million-token runs with the same three text checkpoints and a half-life of 1,024 writes, median prefill rose from 175,598 to 189,001 bytes/s and median decode fell from 472 to 447 µs. Continuous loss agreed to eight decimal places at 2.59648862 bits/byte. Scoring throughput rose from 140,815 to 147,911 bytes/s.

The matched 64-write training recipe improved from 105,425 to 109,223 bytes/s with the same median 2,048-byte loss to six decimals. Rerunning the nine held-out synthetic streams at a half-life of 1,024 writes gave 212/216 again, with zero relative gap drift in every stream.

### Proportional decay pilot

An offline pilot advanced decay by the sum of write strengths, so a weak write contributed less aging than a strong one. On the first 131,072 validation bytes, the best frozen setting among 2, 4, 8, 16, 32, 64, 128 and 256 was a half-life of 4 units of write strength. Its median was 2.61405 bits/byte versus 2.61359 for the 64-write binary rule. After three matched training runs, the proportional pilot reached a median 2.59675 bits/byte over one million bytes. The trained binary rule had reached 2.58111. The pilot used a scratch scan override.

### Longer training windows with write-based decay

The follow-up compares 256-byte windows (batch eight) with 1,024-byte windows (batch two) for the two-layer sparse delta model. Every run used 500 updates, 1,024,000 training bytes, and seeds 7, 19, and 42 across runs. Both lengths trained on the same WikiText-2 split, using different sampled training windows. For validation, the models scored the same sampled 2,048-byte windows and the same first one million predicted bytes in one continuous stream, using 512-token scoring chunks. The table reports three-seed medians.

| Training window | Half-life during training and scoring | 2,048-byte windows (bits/byte) | Continuous 1M (bits/byte) | CPU training bytes/s |
| ---: | --- | ---: | ---: | ---: |
| 256 | Disabled | 2.6069 | 2.6557 | 109,762 |
| 256 | 64 active writes | 2.5938 | 2.5811 | 105,425 |
| 1,024 | Disabled | 2.6507 | 2.6587 | 71,116 |
| 1,024 | 64 active writes | 2.6519 | 2.6575 | 71,519 |
| 1,024 | 1,024 active writes | 2.6595 | 2.6556 | 71,676 |

All five recipes carried 9,728 bytes of state during scoring. At this budget, the longer training windows increased training time per byte and gave higher loss than the 256-byte recipe trained with a 64-write half-life. Training the 1,024-byte model with a 64-write half-life raised continuous loss at each of the three seeds relative to its 256-byte counterpart. [Reproduction commands](reproduction.md#wikitext-2)

### Two half-lives in one delta matrix

`--delta-half-life 64 --delta-slow-half-life 1024 --delta-decay writes` applies 64-write retention to the first half of the value columns and 1,024-write retention to the remaining columns. With an odd value width, the slow group gets the extra column. The value projection and output projection can learn how to use both groups. Both share the same addresses and write gate. Parameter count and persistent state size are identical to the scalar delta model with the same dimensions.

At each step, Saturn first applies the corresponding retention factor to each column of the incoming state, then uses the same delta correction at the current key. In a block, dividing each payload column by its cumulative retention makes the correction depend on the same triangular system for every column. The scan multiplies each read and carried column by its cumulative retention. The fastest half-life bounds this normalization. Per-column scaling adds a temporary retention tensor during the scan. With a write-based clock, both groups retain their state exactly through a zero-write gap.

This combines the delta correction with multiple retention timescales on the shared-address value axis. RetNet uses multiple decay rates across its retention heads, and Gated DeltaNet combines a forgetting gate with the delta rule. [RetNet](https://arxiv.org/abs/2307.08621) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464)

The comparison uses separately trained models for each workload and decay setting, with matched seeds 7, 19, and 42. All half-lives count active writes. The synthetic models trained on 921,600 tokens per seed. Each seed was evaluated on the same two one-million-token episodes with 64 bindings, 256 rewrites, and dense unmarked distractors, for 144 predictions per setting. The byte models trained on 1,024,000 bytes per seed in 256-byte windows. Their continuous score is the median over seeds on the first million next-byte predictions of the pinned WikiText-2 validation split. [Reproduction commands](reproduction.md#two-delta-half-lives)

| Half-life in active writes | One-million-token recall | WikiText-2 bits/byte |
| --- | ---: | ---: |
| 64 | 124/144 | 2.58111 |
| 1,024 | 141/144 | 2.59955 |
| 64 and 1,024 | 136/144 | 2.60233 |

All runs used PyTorch 2.15.0 with FP32 on CPU. Each recall model had 48,705 parameters and carried 4,864 bytes of state. Each byte model had 96,514 parameters and carried 9,728 bytes. Matrix drift across the synthetic gap was zero for every setting.

The two-half-life model recovered 12 more queries than the 64-write model. The 1,024-write model had the highest recall and also scored 0.00277 bits/byte lower than the two-half-life model. The 64-write model had the lowest byte loss in this comparison.

## Related work

[Gated DeltaNet](https://arxiv.org/abs/2412.06464) · [Zoology](https://arxiv.org/abs/2312.04927)

Heimdall2's Bifrost results motivate testing exact distant recall separately. The fixed bank probes also give Mercury a concrete memory access pattern to simulate, including contention and write visibility. The current numbers come from CPU code. [Heimdall2](https://github.com/ValeroisAI/Heimdall2) · [Mercury banked SRAM](https://github.com/ValeroisAI/Mercury/blob/main/docs/verification/shared-sram-rtl.md)
