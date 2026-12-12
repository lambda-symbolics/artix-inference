# FLUNG 8B on the Radeon RX 7800 XT

This is an experimental HIP decoder for [FLUNG 8B](https://huggingface.co/black-forest-labs/flung-8b). It accepts token IDs and produces one reply per request. You need HIP and rocBLAS for inference. You only need PyTorch for conversion and numerical checks.

The 34 transformer blocks have ternary QKV, attention output, SwiGLU input and SwiGLU output matrices. Each coefficient is zero or the positive or negative group scale. There are two bits per trit and one FP16 scale per group. With 16 weights per group this costs 3 bits per weight. With four it costs 6. These figures exclude the FP16 embedding table, input projection, vocabulary head, normalization scales and time tables. The optional second plane is an additive correction, so the sum is **not ternary**.

## Convert the checkpoint

Black Forest Labs licenses the weights under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The calibration data is [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC BY-SA 3.0). Download both separately. Keep the converted weights and traces outside this checkout.

Run the following commands from `flung/`. I used Python 3.12, PyTorch 2.11.0+cu128, NumPy 2.5.5, tokenizers 0.23.3 and safetensors 0.8.0 on an 8 GiB CUDA GPU. The converter reads one layer at a time.

```sh
export data=$HOME/flung-data
mkdir -p "$data"
rev=38e2406e4850e04e78f2032a7ad4c07e57ce81fe
hf download black-forest-labs/flung-8b model.safetensors tokenizer.json --revision "$rev" --local-dir "$data"
rev=bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a
curl -fL "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/$rev/databricks-dolly-15k.jsonl" -o "$data/dolly.jsonl"
export OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True
python fit.py
python convert.py "$data" "$data/fine.bin" --group 4 --steps 32 --damping .35 --iterations 24
```

For the smaller format use `--group 16` instead of `--group 4`. To reproduce the residual comparison, run `python convert.py "$data" "$data/first.bin" --planes 2` with the defaults for all other options. Select either the first plane or both at inference. The whole file occupies device memory in either case.

The time tables depend on the grid. To compare grids on **identical** projection weights, compute a new table on the conversion machine. Run the second command wherever the packed model resides. It requires only the Python standard library.

```sh
python retime.py "$data" "$data/grid64" --steps 64
python retime.py "$data/fine.bin" "$data/fine64.bin" --tables "$data/grid64"
```

## Build and run

On the AMD machine, set `data` to the directory containing the model and tokenizer. Select the gfx1101 GPU and make sure it has room for the model, scratch buffers and KV cache. The cache costs 487,424 bytes per token of prompt and reply capacity. Use a smaller budget if the entire context will not fit.

```sh
export PATH=/opt/rocm/bin:$PATH LD_LIBRARY_PATH=/opt/rocm/lib
hipcc --offload-arch=gfx1101 -std=c++17 -O3 check.hip -o "$data/check"
hipcc --offload-arch=gfx1101 -std=c++17 -O3 run.hip -lrocblas -o "$data/flung"
"$data/check"
python cli.py "$data/tokenizer.json" 'What is 17 + 25?' > "$data/requests"
"$data/flung" "$data/fine.bin" "$data/requests" | python cli.py "$data/tokenizer.json" --decode
```

For each line, supply the plane count, reply budget, unsigned 32-bit seed and prompt IDs, separated by spaces. The default limit for prompt plus reply is 16,384 tokens. Use `--planes 2` in the tokenizer only for a two-plane file. Set `--budget 32` for very short answers. This changes the block length and can change the answer. Send multiple lines in one invocation to amortize the model load. Read reply IDs from stdout and timings from stderr.

Use `--example question.txt answer.txt` to include an earlier exchange before your message. Put the user request in the first file and the assistant reply in the second. Use plain UTF-8 text without chat markers. Repeat `--example` for more exchanges. Count the examples towards the 16,384 tokens. Omit `--example` if you use `--guide` or `--decode`.

For dense attention, try `--block 64` or `--block 32` to generate shorter blocks without cutting the reply budget. For example, with `--budget 256 --block 64` you can generate up to four blocks. Each new block has access to the completed ones. I use 128 tokens per block for the prompt and, by default, for the reply. In a request file, put `:64` or `:32` between the seed and the first prompt ID.

With `FLUNG_CONTEXT=ring,q8,recall`, you can put a token offset between the seed and the first prompt ID. For example, use `@4096` to save the keys and values for prompt tokens 4,096 through 4,223. Count from zero. The 128 tokens must fit after the first block and before the last 896 tokens. For a prompt of length `n`, the first block has `1 + (n - 1) % 128` tokens. Omit the offset for automatic recall.

Use `--temperature 0.5` to change the temperature during denoising. The default is 0.3. You can use values from 0.05 to 1. In a request file, put `^0.5` immediately before the first prompt ID, after any block size or offset.

At each step I divide the logits by the temperature before I compute the probabilities. I use the top 90% of the probability mass to estimate the clean embedding for the next step. For the reply I use the token IDs that have the highest logits.

## Watch the text emerge

Use SBCL in a UTF-8 terminal. Put [Clinedi](https://github.com/lambda-symbolics/clinedi) (`3379d5c`), `yason` and their dependencies on the ASDF source path. Run `sbcl --script watch-test.lisp` to check the viewer without a GPU.

For live prompts, set `FLUNG_BACKEND` to the path of an executable. Pass the step limit as the only argument. Read one request from standard input. Write the guesses and reply to standard output. For example, on a dedicated Linux GPU, save this script as `$data/watch-local`:

```sh
#!/bin/sh
set -eu
case "$1" in
  16) model=fine16.bin ;;
  32) model=fine.bin ;;
  64) model=fine64.bin ;;
  *) exit 2 ;;
esac
export FLUNG_STEPS=1
exec "$data/flung" "$data/$model" /dev/stdin
```

Start at 32 steps if you only have `fine.bin`. For the other grids, prepare the corresponding files as described above. Run these commands from `flung/`:

```sh
export data=$HOME/flung-data
chmod +x "$data/watch-local"
export FLUNG_BACKEND="$data/watch-local" FLUNG_TOKENIZER="$data/tokenizer.json"
sbcl --script watch-main.lisp
```

Enter a prompt for an independent reply. The guesses for the current block appear in cyan. Each mark above the text corresponds to a token position. Yellow means new or changed. Green means unchanged. Dots mark possible ends of the reply. A block ends after four consecutive steps without a change or at the step limit.

- Type `/help` to see the settings and `/quit` to exit.
- Type `/replay` to inspect the last live reply from memory.
- Press Space to pause or resume playback. Press Left or Right to move one step. Press `q` to see the final reply.

To record a reply for `/demo`, copy one encoded request from `$data/requests` to `$data/demo-request`. Replace the fields before the first prompt ID with `1 256 1973 :32 ^0.3`. Use the 64-step model to record the guesses. For playback, you only need the recording and the tokenizer.

```sh
export FLUNG_DEMO="$data/demo.steps"
"$FLUNG_BACKEND" 64 < "$data/demo-request" > "$FLUNG_DEMO"
sbcl --script watch-main.lisp --demo
```

Set `FLUNG_STEPS=1` to print `step OFFSET STEP ID ...` after each denoising step. `OFFSET` is the number of tokens in earlier blocks. `STEP` starts at one in each block. The final line contains the reply IDs and may be empty. Only trim the reply at the first end marker (151645) on the last step of a block.

## How the fit works

For each group, sort the magnitudes. For each possible number of nonzeros, square the sum of the largest magnitudes and divide by their count. Choose the largest score and use the mean of those magnitudes as the scale. This minimizes squared weight error before rounding. Next, hold the trits fixed and fit all scales of each output row jointly by preconditioned conjugate gradients. The objective is squared projection error on calibration activations plus a ridge penalty on the weight error.

I used the final 256 tokens of each of the first 80 eligible Dolly records. I fit the scales on 64 records and evaluated the next 16. Each example had a clean prefix and a noisy 128-token suffix. I sampled eight points on a 32-step grid and used synthetic hints. The table covers 2,048 suffix positions. Cross-entropy and teacher-to-student KL are in nats. Agreement is the fraction of top predictions identical to the BF16 teacher. These are denoising measurements, not perplexity or chat accuracy.

| Projection weights | Cross-entropy | Agreement | KL |
|---|---:|---:|---:|
| Teacher | 4.975 | 100% | 0 |
| Group 16, nearest | 5.424 | 39.3% | 1.750 |
| Group 16, fitted | 6.192 | 61.0% | 1.363 |
| Group 4, nearest | 4.735 | 64.5% | 0.669 |
| Group 4, fitted | 5.265 | 71.3% | 0.413 |
| Group 16, two fitted planes | 5.056 | 77.7% | 0.321 |

After fitting, agreement was higher and KL was lower for both group sizes. Cross-entropy was worse in both cases. I used 16 iterations and damping 0.1 for group 16, and 24 iterations and damping 0.35 for group 4. I did not isolate the effect of group size.

## Baseline on the RX 7800 XT with shared tiles

I used ROCm 10.2.0 and ran one request at a time. Both 32-step files were 6,220,394,768 bytes. For the other schedules I replaced only the time tables. I asked for a story about a lost dog three times per configuration. Each prompt had 25 tokens. I allowed two blocks of 128 tokens per reply. The seeds were 1973, 100 and 200, in that order.

| Projections | Steps per block | Reply lengths | Reply tokens/s | Positions/s | Prefill, 1,058 tokens |
|---|---:|---|---|---|---:|
| Group 4, ternary | 16 | 233, 247, 130 | 140.30, 148.56, 78.21 | 153.97 to 154.15 | 400.46 ms |
| Group 4, ternary | 32 | 245, 250, 255 | 74.60, 76.30, 77.58 | 77.89 to 78.13 | 400.66 ms |
| Group 4, ternary | 64 | 255, 253, 255 | 40.68, 39.29, 41.17 | 39.76 to 41.33 | 421.80 ms |
| Group 16, two planes | 16 | 249, 256, 143 | 147.76, 152.18, 84.81 | 151.83 to 152.18 | 406.29 ms |
| Group 16, two planes | 32 | 253, 254, 256 | 76.21, 76.37, 77.10 | 76.97 to 77.11 | 403.53 ms |

I timed decoding after prefill. I counted each position once per block, even after the end marker. For reply tokens/s I counted only the tokens before that marker. Neither rate includes model loading, cache allocation or tokenization. I measured prefill separately on a repetitive prompt. The 32-step ternary prefill took 19.26 ms for the 20-token capital question and 400.66 ms for the long prompt (2,641 tokens/s).

At 16 steps, parts of the stories degenerated into punctuation in both formats. At 32 steps the English was more readable, though details changed within a story. At 64 steps the ternary stories still had similar openings. I did not run these prompts on the original checkpoint, so I cannot attribute those failures to quantization alone.

For short replies, decoding can finish early after four consecutive steps without a change in token IDs. At 32 steps the ternary answers included Paris, 42 and all ten even numbers. I got a full sentence instead of just the city. With two planes I got just the city. In that run I cut the reply budget from 128 to 32. The time to decode Paris fell from 345 to 170 ms and the time for 42 fell from 295 to 122 ms. The list of even numbers was cut short.

## Signed sums and matrix instructions

For a group of four weights, the dot product is `scale * (t0*x0 + t1*x1 + t2*x2 + t3*x3)`, where the trits are -1, 0 or 1. I tried adding or subtracting the inputs directly and multiplying once per group. There is no division in either dot product.

I also tried two layouts for the RDNA 3 matrix instructions (WMMA). In both, I unpack the weights into FP16 registers and accumulate in FP32. In the first, several waves share an input tile. In the second, I arrange inputs in vectors of 16 by reduction index. Each wave computes 64 rows by 32 columns independently. For narrow outputs I split the dot products across waves and add the partial sums before rounding to FP16.

I ran `check.hip` on synthetic group-4 weights and 128 input rows. The times are medians of seven batches of ten projections. They include input reordering and any reduction of partial sums. I compared the results with CPU dot products before timing.

| Projection | Inputs | Outputs | Shared tile | Independent waves | Splits | Signed sums |
|---|---:|---:|---:|---:|---:|---:|
| QKV | 3,584 | 10,752 | 0.280 ms | 0.237 ms | 2 | |
| Attention output | 3,584 | 3,584 | 0.104 ms | 0.090 ms | 4 | 0.903 ms |
| SwiGLU input | 3,584 | 19,200 | 0.457 ms | 0.373 ms | 1 | 4.281 ms |
| SwiGLU output | 9,600 | 3,584 | 0.269 ms | 0.224 ms | 4 | |

The direct version took about 11.5 times as long as WMMA on the widest projection. This comparison covers one implementation of signed sums on this GPU. The savings in storage apply to all three versions.

## Full runs at 32 steps

I repeated the three story requests on the same group-4 file after the change to independent waves. I also used fixed-point sums for the top-p histogram and sorted the selected IDs by vocabulary index for the embedding expectation. Previously the order depended on the timing of atomic additions. The temperature was 0.3 and top-p was 0.9 in both runs.

| Engine | Reply lengths | Reply tokens/s | Positions/s | Prefill, 1,058 tokens |
|---|---|---|---|---:|
| Shared tiles | 245, 250, 255 | 74.60, 76.30, 77.58 | 77.89 to 78.13 | 400.66 ms |
| Independent waves | 251, 255, 255 | 86.09, 87.43, 87.24 | 87.58 to 87.81 | 359.64 ms |

All three requests took 64 denoising passes over two blocks. Throughput rose by about 12% for the same number of positions. I repeated all three requests in the same process and got identical token IDs for each seed. The second story went off topic and became incoherent. The first-step check against PyTorch matched all 128 top predictions. Relative L2 error was 0.00392 for the logits and 0.0000181 for the embedding expectation.

Set `FLUNG_PROFILE=1` to time the third step of full blocks near the start of the sequence. I left profiling off for the table.

## Short blocks

For group-4 blocks of up to 32 tokens, I used smaller wave tiles and split the two narrow projections eight ways. I padded the inputs to 32 rows in both implementations. The 128-row timings above predate this change.

I repeated the synthetic projection benchmark at 32 rows. For each new tile and split count, I checked all 8,192 outputs at 128 inputs and 256 outputs per row against CPU dot products. I also checked 1,024 samples per model shape.

| Projection | Shared 32×64 tile | Independent wave | Wave tile | Splits |
|---|---:|---:|---:|---:|
| QKV | 0.088 ms | 0.077 ms | 32×32 | 4 |
| Attention output | 0.059 ms | 0.034 ms | 32×32 | 8 |
| SwiGLU input | 0.138 ms | 0.124 ms | 32×16 | 1 |
| SwiGLU output | 0.154 ms | 0.072 ms | 32×32 | 8 |

The sum of the four medians fell from 0.439 to 0.307 ms. I then timed prefill plus generation on the same group-4 model at 32 steps, seed 1973. I ran four fresh processes in order: shared, independent, independent, shared. In each process I excluded model loading and one warmup, then repeated the first three questions three times with a 32-token budget.

| Question | Passes | Reply tokens | Shared median | Independent median |
|---|---:|---:|---:|---:|
| Capital of France | 5 | 7 | 130.5 ms | 99.3 ms |
| Addition | 6 | 2 | 153.5 ms | 116.9 ms |
| Even numbers | 6 | 32 | 153.4 ms | 116.9 ms |

Across 18 requests per build, median latency fell from 153.0 to 115.1 ms. The slowest requests took 281.9 and 160.9 ms respectively. Both builds returned identical token IDs on every repetition. The capital was correct but the reply included a sentence. The addition was correct. The list stopped at 14 when the budget ran out.

On the padded warmup, all 32 first-step top predictions matched PyTorch. Relative L2 error was 0.00325 for the logits and 0.0000220 for the embedding expectation.

## Partial blocks above 32 tokens

For group-4 projections I round the row count up to a multiple of 32. At 64 and 96 rows I use one wave per 64×32 or 96×32 tile. I split QKV four ways and both narrow projections eight ways. Above 96 rows I use the full 128-row kernel. Previously I used shared tiles for 33 to 127 rows.

I checked each new combination of tile and split count against CPU dot products on all outputs of a small matrix and on 1,024 samples per model shape. Here are the medians in milliseconds for the synthetic projections:

| Rows | Tile | QKV | Attention output | SwiGLU input | SwiGLU output |
|---:|---|---:|---:|---:|---:|
| 64 | Shared 64×64 | 0.155 | 0.081 | 0.247 | 0.204 |
| 64 | Independent 64×32 | 0.129 | 0.054 | 0.199 | 0.122 |
| 96 | Independent 96×32 | 0.175 | 0.070 | 0.268 | 0.166 |

I repeated the four-process comparison against `62d6ac3` using `--short 96 64 112`. Each row shows the median of 18 requests per build, including prefill and excluding load and warmup.

| Reply budget | Shared | Independent | Latency reduction |
|---:|---:|---:|---:|
| 64 | 207.6 ms | 169.9 ms | 18.2% |
| 96 | 298.8 ms | 216.6 ms | 27.5% |
| 112 | 303.1 ms | 271.5 ms | 10.4% |

I got identical reply IDs across builds and repetitions. At all three budgets the list was complete and took 44 tokens. At 112 the list took 10 denoising passes instead of 11, so part of the time saved on that question came from stopping earlier. The other pass counts matched. Splitting a sum changes the order of floating-point additions, so other prompts can give different answers.

On the 96-token warmup, all 96 first-step top predictions matched PyTorch. Relative L2 error was 0.00410 for the logits and 0.0000125 for the embedding expectation.

## Full blocks after the changes to prefill

I compared `944ebe9` and `0748a72` on the RX 7800 XT. I ran the default probes in four fresh processes in this order: old, new, new, old. I used the same group-4 `fine.bin` at 32 steps. Both builds used the short prefill for the 25-token story prompt. The earlier 87.8 positions/s run predates that change and had different reply lengths.

For each seed I timed two decodes per build. Each took 64 denoising passes over two blocks of 128 positions. Here are the mean rates after prefill:

| Seed | Reply tokens | Old reply tokens/s | New reply tokens/s | Old positions/s | New positions/s |
|---:|---:|---:|---:|---:|---:|
| 1973 | 250 | 85.14 | 100.43 | 87.18 | 102.84 |
| 100 | 131 | 44.79 | 52.69 | 87.53 | 102.95 |
| 200 | 252 | 86.03 | 101.22 | 87.40 | 102.83 |

Across the six decodes per build, throughput rose from 87.37 to 102.87 positions/s. I counted 1,266 reply tokens in 1,536 positions. The pooled rate rose from 72.01 to 84.79 reply tokens/s and the median from 85.14 to 100.43. At seed 100 I decoded all 128 positions of the second block for just three reply tokens.

I recoded the trits once on upload. I used the top two bits of each FP16 value to represent -2, 0 and 2, then halved the FP32 sum before rounding. I read adjacent channels together in each lane. I also made three changes outside the matrix kernels:

1. I packed the inputs during normalization, head transposition and SwiGLU.
2. I combined the two QKV sums during head preparation.
3. I reused the exponentials in short softmax rows.

I got identical token IDs for all 13 requests across the four processes. The first-step logits and embedding expectation on the warmup were byte-for-byte identical. All 128 top predictions matched PyTorch. The relative L2 errors were 0.00392 for the logits and 0.0000181 for the expectation.

### Sampler and normalization

I repeated the comparison against `944ebe9` after two more changes. In `1174edf` I counted the sampler offsets in parallel. In `74c60fe` I combined the four partial sums for the attention and SwiGLU outputs during normalization. I added them in the same order and rounded to FP16 before applying the gate.

| Build | Pooled positions/s | Pooled reply tokens/s | Median reply tokens/s |
|---|---:|---:|---:|
| `944ebe9` | 87.45 | 72.08 | 85.20 |
| `74c60fe` | 103.61 | 85.40 | 101.19 |

I measured 101.37 and 101.00 reply tokens/s for seed 1973, 53.11 and 53.00 for seed 100, and 101.98 and 101.86 for seed 200. All 13 replies and the first-step trace matched byte for byte across the four processes. All 128 top predictions matched PyTorch.

## Reproduce the probes

```sh
python probes.py --tokenizer "$data/tokenizer.json" > "$data/probes"
FLUNG_TRACE="$data/trace" "$data/flung" "$data/fine.bin" "$data/probes" > "$data/replies"
python probes.py --repetitions < "$data/replies"
python cli.py "$data/tokenizer.json" --decode < "$data/replies"
```

For the 32-token comparison, add `--short 32` to the first command and omit the story repetition check. Use the same requests for both builds. For each timed line on stderr, add `prefill_ms` and `decode_ms` before taking the median.

Exclude the first request from timings. Only the first denoising step of this warmup is saved in the trace. To test both planes, add `--planes 2` to the first command and use `first.bin` in place of `fine.bin`. For the numerical check, copy the trace and requests to the conversion machine and use the same packed model:

```sh
python verify.py "$data/fine.bin" "$data/probes" --trace "$data/trace"
```

I compared HIP logits against a PyTorch pass on the unpacked weights and the same noise. All 128 top predictions matched for each of the five runs. Relative L2 error ranged from 0.00296 to 0.00406 for logits and from 0.0000178 to 0.0000216 for the embedding expectation computed from the HIP logits. This checks one step, not a whole trajectory. Use the default FP32 residuals. I saw overflow at layer 25 in the two-plane check with `--half`.

## Recall in long prompts

I put a fact about the color of a lantern at the start, middle or end of a synthetic weather log. I asked for the color in one word. The prompt lengths include the question and the chat template. I used `fine.bin` on the RX 7800 XT, seed 1973 and a budget of 128 positions. I excluded one warmup request per run.

```sh
python context.py "$data/tokenizer.json" 128 1024 4096 8192 16256 > "$data/logs"
FLUNG_CONTEXT=ntk4 "$data/flung" "$data/fine.bin" "$data/logs" > "$data/colors"
python context.py "$data/tokenizer.json" 128 1024 4096 8192 16256 --score < "$data/colors"
```

Unset `FLUNG_CONTEXT` for the baseline. For experiments, separate the options by commas. Choose at most one of `ntk4` and `linear4`.

- `ntk4`: Multiply the RoPE base by 4 raised to the power 32/31. This divides the lowest frequency by four and preserves the highest frequency.
- `linear4`: Divide all RoPE positions by four instead.
- `q8`: Store each key and value as 64 signed bytes and one FP32 scale. Expand one layer at a time for rocBLAS.
- `ring`: Keep the first block and up to 896 recent positions. For a full block, that covers the active block and six preceding blocks. Use the original positions for RoPE. In this mode you can supply up to 176,128 tokens for the prompt and reply combined through the ID interface.
- `prune`: With `ring`, skip prefill work that cannot affect the final ring or the saved span. Use the same token IDs, positions and cache slots as for the full pass.

I counted a one-word answer as exact after ignoring case, surrounding whitespace and trailing periods or exclamation marks. The `present` column also counts longer replies that contain the word. The last column of the scoring output is the largest count of any one token in the reply.

Here are the exact counts out of three. Both times are means in seconds at 16,256 prompt tokens. Decode time includes all denoising steps up to early exit or the limit of 32 steps.

| Option | 128 | 1,024 | 4,096 | 8,192 | 16,256 | Prefill | Decode |
|---|---:|---:|---:|---:|---:|---:|---:|
| Default | 3 | 3 | 3 | 1 | 0 | 10.93 | 1.87 |
| `ntk4` | 3 | 3 | 1 | 3 | 1 | 10.92 | 1.54 |
| `linear4` | 0 | 0 | 0 | 0 | 0 | 10.96 | 6.36 |
| `q8` | 3 | 3 | 3 | 1 | 0 | 12.53 | 2.18 |
| `ring` | 3 | 3 | 1 | 1 | 1 | 5.04 | 0.27 |

At 4,096 tokens, all three replies under `ntk4` contained the right word. At 16,256 tokens, I only got an exact answer at the last position under `ntk4` or `ring`. At that length, one reply under each of the default and `q8` settings contained the right word.

For 16,384 slots I allocated 7,616 MiB for FP16 keys and values. For Q8 I allocated 4,046 MiB for the compressed data and 224 MiB for expansion. Both runs needed 224 MiB for attention scores. I sampled free VRAM every 200 ms. The most frequent readings rounded to the nearest MiB were 2,009 for FP16 and 5,301 for Q8.

### Rotate the colors at 8,192 tokens

In the first sweep I used a different color for each position. To separate color from position, I used `--rotation` values 0 through 5 in both preparation and scoring. I tested the same 18 prompts under both settings. These counts include the three original cases. Times are means in seconds.

| Option | First | Middle | Last | Exact | Prefill | Decode |
|---|---:|---:|---:|---:|---:|---:|
| Default | 0/6 | 0/6 | 6/6 | 6/18 | 3.70 | 0.66 |
| `ntk4` | 3/6 | 6/6 | 6/6 | 15/18 | 3.70 | 0.74 |

I got nine more answers right under `ntk4`. All three errors under `ntk4` were at the first position. The counts for word presence matched the exact counts.

### Prompts of 172,016 tokens

```sh
python context.py "$data/tokenizer.json" 172016 > "$data/long"
FLUNG_CONTEXT=ring,ntk4,q8 "$data/flung" "$data/fine.bin" "$data/long" > "$data/colors"
python context.py "$data/tokenizer.json" 172016 --score < "$data/colors"
```

I processed every token at a mean rate of 3,226 tokens/s. Prefill took 53.33 s on average. Decode took another 0.34 s. I only got the last color right. I got the same result at 8,192 and 16,256 tokens under these combined settings.

The first block had 112 tokens. I kept that block and reused the other 896 slots in a ring. The compressed keys and values occupied 248.92 MiB. I used another 13.78 MiB each for expansion and scores. The most frequent reading of free VRAM was 9,517 MiB.

The first fact was visible throughout the run. The middle fact was about 86,000 tokens before the question. Apart from the first block, each layer had access to the active block and six preceding blocks. Even across 34 layers, the maximum reach was 26,112 positions before the active block.

### Select passages before inference

I used the default decoder for this comparison. I shortened each 172,016-token prompt to 1,008 tokens on the CPU. I kept the first block and the last two blocks. I chose five more blocks in two ways:

- For truncation I took the five most recent blocks that were left.
- For lexical selection I took the five blocks that shared the most tokens by weight with the question. I counted each distinct match once per block. For a token in `n` of the `N` candidate blocks, I used the weight `log((N + 1) / n)`. I broke ties in favor of earlier blocks.

I put the blocks in source order and numbered the positions from scratch. I used the last 20 token IDs as the query. I checked that these IDs were identical across all requests. They covered the question and the chat delimiters.

```sh
unset FLUNG_CONTEXT
python context.py "$data/tokenizer.json" 172016 --rotation 0 --decoys > "$data/long"
python select_blocks.py < "$data/long" > "$data/short"
"$data/flung" "$data/fine.bin" "$data/short" > "$data/colors"
python context.py "$data/tokenizer.json" 172016 --rotation 0 --decoys --score < "$data/colors"
```

For truncation, pass `--truncate` to `select_blocks.py`. For plain logs, omit `--decoys` from both calls to `context.py`. I used rotations 0 through 5 to test all six colors at each position. In the logs that had decoys, I added a fact about a lantern elsewhere or a flag in the tower after every 17 weather reports.

Each count is the number of exact answers out of six. I got the same counts for word presence. Times are means in milliseconds for the 1,008 tokens that I sent to the GPU.

| Log | Method | First | Middle | Last | Prefill | Decode |
|---|---|---:|---:|---:|---:|---:|
| Plain | Truncation | 6 | 0 | 6 | 282 | 253 |
| Plain | Lexical | 6 | 6 | 6 | 282 | 249 |
| Decoys | Truncation | 6 | 0 | 6 | 283 | 228 |
| Decoys | Lexical | 4 | 6 | 6 | 283 | 258 |

I checked the text of the shortened prompts. After truncation all 12 middle facts were missing. After lexical selection all 36 facts were present. Both wrong answers were for facts in the first block of logs that had decoys.

Lexical selection took 4.55 ms on average for plain logs and 7.39 ms for logs that had decoys. I excluded tokenization and I/O. I asked the same question about the same tower in every log. The six colors are variations on the same task.

### Query-dependent sparse attention

I processed the full prompt on the RX 7800 XT. I used `ring,ntk4,q8` as the baseline. You can try two options separately or together under `ring,q8`:

- `recall`: Save the keys and values for 128 tokens in all 34 layers before eviction. Put them back in the ring just before the last prompt block. Use the slot of the second oldest of the seven blocks. The saved span is visible during the last prompt block and the first 128 positions of the reply.
- `rebase`: Rotate the keys of the first block to positions just before the oldest block in the ring. If you also use `recall`, rotate the retrieved keys to the positions of the block they replace. Apply the rotations after Q8 expansion so that the angles do not accumulate across denoising steps.

For `recall`, I used the last 20 prompt IDs as the query on the CPU. I ranked the blocks between the first and last blocks by the same weighted token overlap as above. I skipped retrieval if there was no match or if the best block was still in the ring. Otherwise I centered the span on the rarest match in that block. I kept the span within the evicted region. I used the same span for all heads. The choice depends on the words in the question rather than learned attention scores.

At 8,192 tokens the middle fact crossed a block boundary. The last word in the block was “is”. The color was at position 4,096 in the next block. I missed the answer when I saved the aligned block. After centering I saved positions 4,031 through 4,158.

I compared the same prompt IDs at rotation 0. I timed three requests per length. Times are means in seconds. I included the CPU search and the copies on the GPU in the prefill time. In the table, “both” means `recall,rebase` in addition to the baseline.

| Tokens | Ring exact | Both exact | Ring prefill | Both prefill | Ring decode | Both decode |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 3/3 | 3/3 | 0.033 | 0.033 | 0.514 | 0.513 |
| 8,192 | 1/3 | 3/3 | 2.611 | 2.602 | 0.262 | 0.466 |
| 16,256 | 1/3 | 3/3 | 5.235 | 5.223 | 0.279 | 0.701 |
| 172,016 | 1/3 | 3/3 | 53.326 | 53.355 | 0.344 | 0.287 |

At 172,016 tokens the retrieved span for the middle fact started at 85,928. The spare block cost 31.61 MiB on top of the 248.92 MiB ring. The most frequent reading of free VRAM was 9,485 MiB. The number of denoising steps varied across answers. At 16,256 tokens the last answer took all 32 steps when I enabled both options.

The first fact was already in the cache. At 8,192 and 16,256 tokens I got the first and last answers right under `rebase` alone. I missed the middle one both times. In the earlier experiment on aligned blocks I only got the last answer right under `recall` alone.

#### Two questions about the same log

```sh
python context.py "$data/tokenizer.json" 8192 --paired --rotation 0 > "$data/pair"
FLUNG_CONTEXT=ring,ntk4,q8,recall,rebase "$data/flung" "$data/fine.bin" "$data/pair" > "$data/colors"
python context.py "$data/tokenizer.json" 8192 --paired --rotation 0 --score < "$data/colors"
```

I put a fact about the tower a third of the way through the log and a fact about the barn two thirds of the way through. I changed one token in the question from “tower” to “barn”. I used a fresh prefill for each question. For the controls, omit either `recall` or `rebase` from `FLUNG_CONTEXT`.

At 8,192 tokens I used rotations 0 through 5. I checked that the last 20 IDs were identical across rotations for each place. Every time I switched the question, the start of the retrieved span changed from 2,661 to 5,389. In all 12 requests the place in the question matched the place at the center of the span.

| Added to `ring,ntk4,q8` | Exact | Color present | Mean prefill | Mean decode |
|---|---:|---:|---:|---:|
| `rebase` | 0/12 | 0/12 | 2.620 s | 1.006 s |
| `recall` | 12/12 | 12/12 | 2.621 s | 0.554 s |
| `recall,rebase` | 11/12 | 12/12 | 2.623 s | 0.450 s |

I asked for one word. The one inexact answer under `recall,rebase` contained two words.

I repeated the comparison at 172,016 tokens for rotation 0. I checked that the two prompts differed by one token. The retrieved span started at 57,271 for the tower and 114,594 for the barn. I got the same offsets whether or not I rotated the keys.

| Added to `ring,ntk4,q8` | Exact | Color present | Mean prefill | Mean decode |
|---|---:|---:|---:|---:|
| `rebase` | 0/2 | 0/2 | 53.335 s | 0.812 s |
| `recall` | 0/2 | 0/2 | 53.363 s | 0.561 s |
| `recall,rebase` | 2/2 | 2/2 | 53.279 s | 0.294 s |

At this length I retrieved both passages under `recall` alone and got both answers wrong. I needed the position change as well to get both colors right. I tested one pair of questions at this length. Both questions used the same words as the facts in the log.

## Questions about source files and measurements

I asked for seven C++ constants and five numbers from the reports in this repository. I used 14 files at `50ccedc`. The questions about code included the file name. The questions about measurements did not.

I got 5 of 12 answers right after a full prefill with `recall`. I inspected the 128 tokens saved for each question. In all seven misses I found the right file name. The span ended before the number in every case. Four spans contained the whole reference fragment. A fifth ended at `batch_size = 512` just before the semicolon. I got the right number in all five cases.

I tried a different search before prefill. If the question included a file name, I searched that file. Otherwise I searched all the files. I gave more weight to words that occurred on fewer lines. I kept underscores in identifiers. I excluded common question words after I saw three matches for `what` in `error.what()`. I sent the file name and the highest scoring line to FLUNG instead of all 14 files.

| Input | Prompt tokens | Exact | Number present | Mean prefill | Mean decode |
|---|---:|---:|---:|---:|---:|
| Question alone | 25 to 29 | 0/12 | 0/12 | 13 ms | 289 ms |
| All files without `recall` | 32,791 to 32,795 | 0/12 | 0/12 | 10,036 ms | 169 ms |
| All files with `recall` | 32,791 to 32,795 | 5/12 | 5/12 | 10,011 ms | 286 ms |
| 128 tokens around the known answer | 153 to 157 | 10/12 | 11/12 | 46 ms | 115 ms |
| One line from the search | 42 to 164 | 12/12 | 12/12 | 29 ms | 96 ms |

I used seed 1973 and a budget of 32 tokens for each reply. I measured one request per question after a warmup. The times exclude file access, the Python search and tokenization. I used the same prompt IDs for both runs over all the files.

I counted an answer as exact if it contained just the number after I stripped whitespace and a final period. With 128 tokens around the known answer, I got the right number plus a unit in one case. In the other miss I got an integer instead of the full decimal.

### Twelve more questions

I kept the same files and search rules. I asked about 12 other numbers. With one line per question I got 11 exact answers. The miss was a question about the percentage reduction in merge time. I retrieved the paragraph about how I split the ordered merge. The measurement of 61.6% was in a different paragraph.

Without the files I got none right. With 128 tokens around the known answer I got all 12 numbers right. In one reply I also got a percent sign. I tested single facts at one seed. I did not test questions that require combining information from several files.

### Line search with all 14 files in the prompt

I used the words in the question to find the best matching line. I centered the 128 tokens for recall on the middle of that line. I did not use the reference answer to choose the line.

I used `ring,ntk4,q8,recall,rebase` for both searches. I kept the same weights and the same 31.61 MiB block for the saved keys and values. With automatic recall, I searched by the last 20 prompt IDs. With `--guide`, I supplied the offset from the line search before the prompt IDs.

I checked that the requests were identical apart from the offset. The prompts had 32,791 to 32,796 tokens. I measured one request per question after a warmup. The times exclude file access, tokenization and the Python line search.

| Questions | Search | Whole reference fragment in the saved span | Exact | Mean prefill | Mean decode |
|---|---|---:|---:|---:|---:|
| First 12 | Automatic | 4/12 | 5/12 | 10,011 ms | 286 ms |
| First 12 | By line | 12/12 | 12/12 | 10,027 ms | 118 ms |
| Next 12 | Automatic | 4/12 | 3/12 | 10,031 ms | 392 ms |
| Next 12 | By line | 11/12 | 11/12 | 10,029 ms | 196 ms |

I got 15 more answers right by line search. On the second set I got `57.28 MiB` with automatic recall and `57.28` with line search. I counted just the second reply as exact.

I got the same 23 answers right with one line per prompt at about 29 ms of prefill. In both tests I missed the reduction in merge time. The saved span covered the description of the algorithm instead of the measurement.

### Try the search

From `flung/`, prepare a message from local files and inspect the line before you encode it:

```sh
python passages.py 'In pool-topk-route.cpp, what is repeats?' ../bench/*.cpp > "$data/message"
cat "$data/message"
python cli.py "$data/tokenizer.json" --budget 32 < "$data/message" > "$data/request"
```

To include all the files and use the best matching line for recall, put the question before `--guide`:

```sh
python cli.py "$data/tokenizer.json" 'In pool-topk-route.cpp, what is repeats?' \
    --budget 32 --guide ../bench/*.cpp > "$data/request"
FLUNG_CONTEXT=ring,ntk4,q8,recall,rebase "$data/flung" "$data/fine.bin" "$data/request" \
    | python cli.py "$data/tokenizer.json" --decode
```

Use at most 176,128 tokens for the prompt and reply in this mode. Check the `@` offset in the request or `recall_start` on stderr. If there is no match, the request has no offset. The offset is also omitted if the middle of the line falls in the first block or in the last 896 tokens. In both cases you get automatic recall.

### Repeat the comparison

Use a Git checkout that includes `50ccedc`. Run these commands from `flung/`:

```sh
probe() { python source.py "$data/tokenizer.json" "$@"; }
run_probe() {
    probe "$@" > "$data/questions" || return 1
    FLUNG_CONTEXT=ring,ntk4,q8,recall,rebase "$data/flung" "$data/fine.bin" "$data/questions" \
        > "$data/replies" 2> "$data/timings"
}
run_probe --mode full && probe --mode full --score --log "$data/timings" < "$data/replies"
run_probe --guide && probe --guide --score --log "$data/timings" < "$data/replies"
for mode in closed oracle snippet; do
    run_probe --mode "$mode" && probe --mode "$mode" --score < "$data/replies"
done
```

For the second set of questions, add `--followup` to both `run_probe` and `probe`. With `--guide`, check the offset in the log against the line search at scoring time. To try the full prompt without retrieval, omit `recall` from `FLUNG_CONTEXT` and run the first comparison without `--guide`.

Use `closed` for the question alone and `oracle` for the passage around the known answer. Use `snippet` for the line search. In `snippet` and in `full` with `--log`, a 1 in the `evidence` column means that the entire reference fragment was in the retrieved text.

## Skip layers during ring prefill

Add `prune` to `FLUNG_CONTEXT` when you use `ring`. I compute all 34 layers for the first block, the last seven blocks and any block that overlaps the saved span. The span can cross a block boundary.

Each block attends to itself, the previous six blocks and the first block. To supply keys and values at layer 34, I need the attention output from layer 33. So I can stop at layer 33 for the six blocks before a group that needs all 34 layers. I can stop at layer 32 for the six before those, and so on. If two groups need the same block, I use the greater depth. At depth zero I skip the block. At the last required layer I save the keys and values and skip attention and the feed-forward network.

I also kept up to four scores per thread in registers for softmax rows of up to 1,024 entries. That covers the entire ring. I computed each exponential once instead of twice for rows of 513 to 1,024 entries.

### Matched prompts on the RX 7800 XT

I repeated the lantern test at rotation 0 and both sets of source questions with `--guide`. I used `ring,ntk4,q8,recall,rebase` for the earlier runs (`be01af5` for the lanterns and `7642280` for the source questions). I added `prune` for `8a2a5e8`. I got identical prompt IDs, recall hints and reply IDs. I measured mean times after one warmup per process. I excluded loading, tokenization and the Python search.

| Prompt | Requests | Earlier prefill | New prefill | Earlier decode | New decode | Exact in both |
|---|---:|---:|---:|---:|---:|---:|
| Lantern, 128 tokens | 3 | 0.033 s | 0.033 s | 513 ms | 522 ms | 3/3 |
| Lantern, 8,192 | 3 | 2.602 s | 2.261 s | 466 ms | 456 ms | 3/3 |
| Lantern, 16,256 | 3 | 5.223 s | 3.863 s | 701 ms | 686 ms | 3/3 |
| Lantern, 172,016 | 3 | 53.355 s | 5.316 s | 287 ms | 277 ms | 3/3 |
| Source, 32,791 to 32,796 | 24 | 10.028 s | 6.130 s | 157 ms | 154 ms | 23/24 |

At 172,016 tokens, prefill took 4.06 s for the first fact and 4.07 s for the last. In both cases I saved the span at offset 112. For the middle fact I saved the span at 85,928 and needed a second group of preceding blocks. That took 7.82 s. These times measure sparse attention, not dense attention over 172,016 tokens.

The effective rate was 172,016 / 5.316 ≈ 32,358 prompt tokens/s. I counted the entire input length, even for blocks that I skipped.

On the source questions I got identical replies in 194 denoising passes per build. I counted 98 reply tokens in 768 positions. After prefill, the pooled rate went from 26.05 to 26.56 reply tokens/s.

### Decode a report summary

I used a report from the same checkout for a longer reply. The prompt had 3,668 tokens. I ran four fresh processes in order: `7642280`, `8a2a5e8`, `8a2a5e8`, `7642280`. I used the same options as above. I excluded the warmup at seed 400 from the timings and compared the first-step logits and embedding expectation from that request.

```sh
for seed in 400 1973 100 200; do
    {
        git show 50ccedc:results/qwen-paired-attention.md
        printf '\nSummarize this report in 200 words. Explain what worked and what did not. Include the measured results.\n'
    } | python cli.py "$data/tokenizer.json" --budget 256 --seed "$seed"
done > "$data/summary-requests"
FLUNG_CONTEXT=ring,ntk4,q8,recall,rebase,prune FLUNG_TRACE="$data/trace" \
    "$data/flung" "$data/fine.bin" "$data/summary-requests" > "$data/replies" 2> "$data/timings"
```

All four first-step traces matched byte for byte. For each seed I got the same reply IDs and pass counts across all four processes. Each build produced 1,536 tokens in 1,536 positions over six timed requests. Pooled decode throughput rose from 103.92 to 107.30 reply tokens/s (3.25%). The median rose from 88.57 to 91.42.

The summaries were poor. At seed 100 I saw a long run of the digit 8 and counted only 93 distinct four-token sequences out of 253. That reply took 35 passes instead of the 64 at seeds 1973 and 200. It raised the pooled rate for both builds.

I repeated the same four requests twice on `8a2a5e8`, once with `FLUNG_CONTEXT=ring,prune` and once with `FLUNG_CONTEXT` unset. I excluded seed 400 again. In both runs I counted 192 denoising passes over 768 positions.

| Attention | Mean prefill | Mean decode | Reply tokens | Pooled reply tokens/s |
|---|---:|---:|---:|---:|
| Ring without recall or scaling | 0.983 s | 2.669 s | 637 | 79.56 |
| Dense | 1.212 s | 3.811 s | 474 | 41.46 |

I saw fewer repetitions with dense attention, but the figures were unreliable. At seed 100 I got a reduction of 63% for the paired union. I measured 16.3% on average across the ten layers in the report.

### Find percentages in the source files

After the miss on merge time, I changed the line search in `24ce14d`. I now count `percentage` and a number followed by `%` as matches for `percent`. I also ignore `by` in questions. Without that change I found a different percentage.

I regenerated all 24 guided requests. Only the offset for the merge question changed, from 19,930 to 20,109. I repeated the second set of 12 on `8a2a5e8` with `prune`. Only the reply to that question changed. I got `61.6%` instead of the bare number `61.6` that I asked for.

Across both sets I found all 24 reference fragments in the saved spans and all 24 numbers in the replies. I counted 23 exact answers. I tuned the search on the known miss, so this is not a test on new questions.

## Compare reply blocks and denoising steps

I used dense attention on `2f23e1c`. I asked for the same report summary as above, a news story from notes about a library and a 120-word story about a lost key. I rotated the block sizes across seeds 1973, 100 and 200. I allowed 256 tokens per reply. None reached the limit.

```sh
unset FLUNG_CONTEXT
python quality.py "$data/tokenizer.json" > "$data/requests"
for model in fine fine64; do
    "$data/flung" "$data/$model.bin" "$data/requests" > "$data/replies" 2> "$data/timings"
    python quality.py "$data/tokenizer.json" --score "$data/timings" --show report < "$data/replies"
done
```

Each row covers nine replies after warmup. I divided reply tokens by decode time. I counted adjacent identical words without regard to case or punctuation. For sequences of four tokens, I counted every occurrence after the first within each reply. The last column is the mean length of the three stories about the key.

| Steps | Block | Reply tokens/s | Doubled words | Repeated sequences | Words per story |
|---:|---:|---:|---:|---:|---:|
| 32 | 128 | 50.20 | 4 | 8/910 | 52 |
| 32 | 64 | 58.46 | 2 | 11/1090 | 65 |
| 32 | 32 | 50.15 | 1 | 26/1022 | 59 |
| 64 | 128 | 30.22 | 0 | 6/934 | 59 |
| 64 | 64 | 35.12 | 0 | 11/903 | 72 |
| 64 | 32 | 30.69 | 1 | 10/956 | 56 |

I got the highest throughput at 64 tokens per block on both grids. At 64 steps I saw fewer doubled words. I still saw errors in the meaning. At seed 1973 and block size 64, I got a reduction from 5.813 to 8.433 ms. That is an increase.

All 18 news stories contained the seven numbers from the notes. At seed 200 and block size 128, I got both a closure and a reopening on March 14 at 32 steps. At 64 steps I got the closure twice. Use `--show library` or `--show story` to read those replies.

## Summarize percentage changes by section

For Markdown reports, try one request per heading. I keep paragraphs that contain a number followed by `%`. I include the heading and ask for one sentence about the measurements. Each reply has a budget of 128 tokens.

```sh
unset FLUNG_CONTEXT
git show 50ccedc:results/qwen-paired-attention.md > "$data/report.md"
summary() { python summary.py "$data/tokenizer.json" "$data/report.md" "$@"; }
summary > "$data/requests"
"$data/flung" "$data/fine.bin" "$data/requests" > "$data/replies" 2> "$data/timings"
summary --decode < "$data/replies"
```

Check stderr for percentages that appear in just the source or just the reply. I compare the digits and decimal point. Check the direction and the measurement by hand. Source percentages can include thresholds and references to other sections.

I used dense attention and 32 steps at seeds 1973, 100 and 200. For the baseline I appended this question to each whole report: “Summarize the percentage changes in this report. Include the exact percentages and say what each one measures.” I counted each distinct measured percentage once per report and seed. I counted both ends of a range and excluded acceptance thresholds. For separate requests I required the number in the section where I reported the measurement.

I chose the prompt and budget on three reports from `results/` at `50ccedc`: `qwen-paired-attention.md`, `compact-decode.md` and `majorana-prefill-ubatch.md`. I summed prefill and decode time across the sections before taking the mean per report. I excluded one warmup per process, loading and tokenization.

| Request | Budget | Percentages found | Replies at limit | Reply tokens/s | Seconds per report |
|---|---:|---:|---:|---:|---:|
| Whole report | 256 | 13/48 | 0/9 | 63.18 | 2.968 |
| Sentence per section | 64 | 36/48 | 10/24 | 115.35 | 1.480 |
| Sentence per section | 128 | 48/48 | 0/24 | 76.80 | 2.743 |
| Bullets per section | 128 | 47/48 | 1/24 | 76.69 | 2.105 |

At 128 tokens I got the 61.6% reduction in merge time and the 3.13% reduction in full fixture time at all three seeds. Even with all 48 numbers correct, I saw a drop in prefill time described as a drop in performance at seed 200. In the bullets I saw a drop of 175.090 MiB reported as 175.09%.

### Try three more reports

I used the same seeds on `contiguous-pool.md`, `majorana-1.md` and `qwen-swift.md` without further changes to the prompt or budget.

| Request | Percentages found | Extra percentages | Reply tokens/s | Seconds per report |
|---|---:|---:|---:|---:|
| Whole report | 12/21 | 13 | 69.86 | 3.199 |
| Sentence per section | 21/21 | 0 | 52.97 | 1.348 |

I counted 615 reply tokens across the sections versus 1,745 for the whole reports. For Swift, I got the 16% time saving on short tasks at all three seeds instead of invented percentages. For contiguous pooling, I got the two increases in prefill time right. I also got both percentages from the table. However, at all three seeds I lost the distinction between the 11.1% time saving at one layer and the 14.0% saving at 16 layers.

## Try one example before the request

I compared the text from `cli.py` against the chat template from the checkpoint. I tried zero, one and two example exchanges on six requests. All 18 matched after I removed the empty thinking block.

```sh
unset FLUNG_CONTEXT
writing() { python writing.py "$data/tokenizer.json" "$@"; }
writing > "$data/requests"
for model in fine fine64; do
    "$data/flung" "$data/$model.bin" "$data/requests" > "$data/replies" 2> "$data/timings"
    writing --score "$data/timings" --show library ferry pool rooms < "$data/replies"
done
```

I used dense attention on `2f23e1c` and 128 tokens per block. I allowed 256 tokens per reply. For each request I alternated the order of the two variants across seeds 1973, 100 and 200. Variant 0 is the request alone. In variant 1 I added an example on another subject.

Each row covers 18 replies after one warmup. I divided reply tokens by decode time. I included prefill in the mean time per request. I counted words in the six stories by splitting on whitespace.

| Steps | Example | Doubled words | Words per story | Reply tokens/s | ms per request |
|---:|---|---:|---:|---:|---:|
| 32 | No | 2 | 50.0 | 51.65 | 1,146 |
| 32 | Yes | 0 | 57.7 | 51.61 | 1,102 |
| 64 | No | 2 | 54.7 | 33.30 | 1,731 |
| 64 | Yes | 0 | 53.0 | 32.36 | 1,659 |

At 32 steps and seed 200 I got two false reports of a reopening. One was about the library and the other was about the bridge. After an example about a race, I got the dates right in both replies. The wording was often close to the notes. At 64 steps I got the exact ferry notes back twice.

For the visitor counts I got both directions and percentages right in all 12 replies. For the pooling table I got the wrong labels in all six replies after the example about fares. I got layer numbers instead of layer counts.

I asked for 120 words about a bakery or a tram. The example about a sailor was 114 words long. None of the 24 stories reached 108 words. All ended in punctuation. In several bakery stories I got more events after the child opened the bakery.

### Ask for four paragraphs

I repeated the two story requests and added two about a kite and a clock. In variant 1 I replaced the example with these instructions:

> Use four paragraphs of three sentences each. Give the characters names. Include dialogue and describe what they see and hear.

```sh
writing --follow-up --block 32 > "$data/requests"
"$data/flung" "$data/fine.bin" "$data/requests" > "$data/replies" 2> "$data/timings"
writing --follow-up --score "$data/timings" --show bakery tram kite clock < "$data/replies"
```

For 128 tokens per block, omit `--block 32`. For 64 steps, use `fine64.bin`. I only counted the 12 stories per variant in this table. I counted paragraphs separated by a blank line. I measured the mean absolute difference from 120 words.

| Steps | Block | Variant | Mean words | Mean error | 108 to 132 words | Four paragraphs | Doubled words | Reply tokens/s | ms per story |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 128 | 0 | 54.5 | 65.5 | 0 | 0 | 3 | 52.77 | 1,230 |
| 32 | 128 | 1 | 96.3 | 23.7 | 0 | 0 | 10 | 99.52 | 1,243 |
| 32 | 32 | 0 | 61.6 | 58.4 | 0 | 0 | 0 | 54.36 | 1,366 |
| 32 | 32 | 1 | 96.6 | 34.4 | 3 | 3 | 0 | 55.16 | 2,105 |
| 64 | 32 | 0 | 58.6 | 61.4 | 0 | 0 | 1 | 32.89 | 2,115 |
| 64 | 32 | 1 | 91.6 | 37.8 | 2 | 6 | 0 | 33.90 | 3,401 |

At 128 tokens per block I got nearly 100 reply tokens/s on the longer stories. Several were incoherent. At 32 tokens per block I got fewer doubled words. At each step count I got just one story that had both four paragraphs and 108 to 132 words. At 64 steps and seed 100 the farmer taught the girl how to fly a kite. I had asked for the reverse.

### Try news notes in list form

Use `--show rail sale` in the follow-up to read the other replies. I used the same example about a race as before. I checked the book sale in all three configurations above. In five of nine replies after the example I got a claim that the school had reached a goal of $1,200 on receipts of $860. Without the example I saw that error once in nine replies. I would check the comparisons even if all the figures match.

## Compare denoising temperatures

I used the decoder at `1627f3c` on the RX 7800 XT. I started at 32 steps and used dense attention throughout. I allowed 256 tokens per reply in blocks of 32. For each subject I used seeds 1973, 100 and 200. I rotated the order of the temperatures across requests.

```sh
unset FLUNG_CONTEXT
temperatures() { python temperature.py "$data/tokenizer.json" "$@"; }
model=fine
compare() {
    temperatures "$@" > "$data/requests"
    "$data/flung" "$data/$model.bin" "$data/requests" > "$data/replies" 2> "$data/timings"
    temperatures "$@" --score "$data/timings" < "$data/replies"
}
compare .15 .3 .5 .7
temperatures .15 .3 .5 .7 --score "$data/timings" --show bakery tram kite clock rail sale < "$data/replies"
compare .3 .5 --fresh
temperatures .3 .5 --fresh --score "$data/timings" --show ring tent violin parcel market swim < "$data/replies"
model=fine64
compare .3 .5 --fresh
```

I first repeated the four requests for stories in four paragraphs and the two requests for news briefs without examples. At 0.3 I got the same reply IDs as before in all 18 cases. I chose 0.5 for comparison with 0.3 on six new subjects. At 0.5 I got the smallest mean absolute error in word count and the most stories in four paragraphs on the original subjects.

I counted 12 stories per row. I excluded one warmup per run. I measured the mean absolute difference from 120 words. Under “Both” I counted stories of 108 to 132 words in four paragraphs. I divided reply tokens by decode time. I included prefill in the time per story.

For the “Plot” column I read the stories in shuffled order for each prompt and seed. I hid the temperatures until I had marked the replies. I counted stories if I could follow the requested events in order, identify who did what and find the requested ending. I allowed awkward wording but excluded contradictory accounts.

| Subjects | Steps | Temperature | Mean words | Mean error | Four paragraphs | Both | Plot | Reply tokens/s | ms per story |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 32 | 0.15 | 89.2 | 35.3 | 2 | 0 | 3 | 56.08 | 1,929 |
| Original | 32 | 0.3 | 96.6 | 34.4 | 3 | 1 | 4 | 55.08 | 2,108 |
| Original | 32 | 0.5 | 99.8 | 25.4 | 6 | 3 | 5 | 55.50 | 2,226 |
| Original | 32 | 0.7 | 104.2 | 27.2 | 3 | 1 | 0 | 55.41 | 2,282 |
| New | 32 | 0.3 | 111.2 | 34.1 | 3 | 1 | 3 | 55.47 | 2,429 |
| New | 32 | 0.5 | 103.1 | 19.4 | 5 | 4 | 1 | 55.82 | 2,202 |
| New | 64 | 0.3 | 105.3 | 27.7 | 8 | 3 | 3 | 33.20 | 3,981 |
| New | 64 | 0.5 | 120.2 | 29.0 | 7 | 2 | 2 | 31.30 | 4,647 |

On the new subjects at 32 steps, I got closer to 120 words at 0.5 than at 0.3 in nine of 12 pairs. Four stories at 0.5 met both targets. In all four, at least one paragraph had fewer than three sentences. At 64 steps the mean length at 0.5 was almost exactly 120 words. The mean error was 29 words per story.

I found no consistent improvement in the plot. Of the 48 stories on new subjects, I counted just one that followed the plot and met both targets. It was the story about the tent at 64 steps, temperature 0.3 and seed 1973.

For the parcel story I asked for a boy to take a parcel next door after a delivery to the wrong house. In several stories a boy from next door took the parcel for himself. I got no clear account of the requested delivery in any of the 12 stories.

In all 12 briefs about the swim I got the amount raised and the goal right. At 64 steps I found a grammatical error in the comparison in four of the six briefs. I also saw a storm named Gale in three of six briefs about the market at 32 steps. I had used the word “Gale” at the start of a note about roof damage.
