# Q-BIT

**English** | [简体中文](./README.zh-CN.md)

**Q-BIT: Breaking the Broad-Retrieval Shortcut in Search-Agent Reinforcement Learning via Observation Bottlenecks**  
East China Normal University

Liang Shan\*, Guoqing Wang\*, Wen Wu<sup>✉︎</sup>, Jingqi Huang, Zhuo Wang, Qingshan Liu, Liang He

[Motivation](#motivation) · [How it works](#how-it-works) · [Features](#features) · [Installation](#installation) · [Results](#results) · [Citation](#citation) · [Acknowledgments](#acknowledgments)

## Motivation

**If two queries lead to the same correct answer, how can a search agent learn which query to use?**

In this HotpotQA example, the agent has identified Barry Bonds and needs to find the network that aired his reality show. Searching for `Barry Bonds` puts the article about the show, *Bonds on Bonds*, at **rank 16**. Adding the television-show clue brings that same article to **rank 1**.

<p align="center">
  <a href="assets/example.png"><img src="assets/example.png" width="400" alt="HotpotQA example. The broad query ranks Bonds on Bonds sixteenth and the more specific query ranks it first. Both receive a final-answer reward of 1."></a>
</p>

With all 16 documents in view, a strong reader can find the answer in either list. **Both queries earn a reward of 1.** With just the first result, the broad query gives the reader a biography, while the specific query gives it the article about the show.

This is the **broad-retrieval shortcut**. When both answers are correct, the final-answer reward gives no extra credit for finding the evidence earlier. The agent can learn to rely on the reader to sift through a long list.

**Query Bottleneck Intervention Training (Q-BIT)** varies how many top-ranked documents the agent can see during training. Evidence at rank 1 survives every bandwidth in this example. Evidence at rank 16 survives only at full bandwidth. Q-BIT measures how much the visible evidence helps predict the correct answer and assigns that credit to the query that retrieved it.

## How it works

1. **Limit what the agent sees.** After the agent issues a query, sample a bandwidth $B$. Keep the top $B$ documents in retrieval order, place them in randomly selected slots, and fill the remaining slots with distractors. The agent uses this observation for its next decision.
2. **Measure the value of the evidence.** A frozen evaluator scores the gold answer twice. The first context contains the retrieved documents in their assigned slots. The second replaces those documents with matched fillers. The difference in mean log-likelihood gives the query utility.
3. **Assign credit to the query.** Accumulate utility over the remaining search steps and normalize returns across active rollouts at the same step. Add the resulting advantage to the corresponding query tokens. All policy-generated tokens still receive the final-answer advantage.
4. **Adapt the bandwidth.** After a uniform warm-up, the scheduler samples difficult bandwidths more often. It uses calibrated utility scores for scheduling and raw utilities for query returns.

## Features

- **Remote dense retrieval over SSH.** Run the E5 encoder and FAISS index on a separate machine to free up GPU memory for policy training. The training host uses the same HTTP endpoint as Search-R1.

  **Chunked loading on [one A100 40GB](#one-a100-40gb).** Our [retriever patch](retriever/search-r1.patch) loads the E5 Flat index in blocks of 200,000 vectors by default. Converting each block to FP16 as it loads avoids a single **60.13 GiB** allocation at startup. The full set of FP16 vectors occupies about **30.06 GiB**.

  **Benchmarks on [two RTX 4090s](#two-gpus).** We served the full Wikipedia 2018 E5 Flat index of **21,015,324 passages**. Over SSH, single-query requests averaged **63.15 ms** and batches of 64 reached **592 queries/s**. Both measurements include network transfer.

  Reducing the FAISS temporary memory reservation lowered peak startup VRAM by **1.25 GiB per GPU**. GPU 0 and GPU 1 peaked at **16.28 GiB and 15.75 GiB** during startup and used **16.16 GiB and 15.71 GiB** at idle after warm-up. See the [setup guide](#2-retrieval-environment) and [benchmark results](#memory-use-and-retrieval-speed).

- **Bug fixes.** We fixed the WebShop indexing bug described in [**verl-agent #252**](https://github.com/langfengQ/verl-agent/issues/252) in our implementation. After `setup.sh -d all` downloaded the full dataset, the index builder still used the default 1,000-item sample. We also fixed several smaller bugs, including a Search-R1 retrieval issue that caused the server to unpack scores even when `return_scores=false`.

- **Qwen3 and Qwen3.5 support.** The official [**Search-R1**](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/train_grpo.sh) training script lists Qwen models through Qwen2.5. We extended it to support both Qwen3 and Qwen3.5.

- **Efficient multi-node, multi-GPU training on bandwidth-limited clusters.** Some university clusters rely on conventional Ethernet for inter-node communication. We developed compatibility and distributed training optimizations for Search-R1, verl-agent, and similar frameworks. When memory permits, each GPU holds a full copy of the policy weights and runs rollouts independently, reducing communication during generation. Replicas still synchronize gradients during training updates. In extreme cases where communication dominates training time, we estimate a potential speedup of **nearly 10×**.

## Installation

[1. Datasets](#1-datasets) · [2. Retrieval environment](#2-retrieval-environment) · [3. Training environment](#3-training-environment)

### 1. Datasets

The training and evaluation datasets released by
[Search-R1](https://github.com/PeterGriffinJin/Search-R1)
are available on
[Hugging Face](https://huggingface.co/datasets/PeterJinGo/nq_hotpotqa_train).

We also provide a more comprehensive collection of the seven
benchmarks on [Google Drive](https://drive.google.com/drive/folders/19MbhG0QyiWMdqaTDx5F_kyR-GMzdaRJD),
organized by dataset and split. Additional train or test sets will be
released in the same folder as they become available.

### 2. Retrieval environment

Our retriever builds on [Search-R1](https://github.com/PeterGriffinJin/Search-R1). If you plan to run retrieval without GPU acceleration or do not need a dedicated retrieval host, follow the [original Search-R1 retrieval guide](https://github.com/PeterGriffinJin/Search-R1/blob/main/docs/retriever.md). You can skip the patch below.

**When should you use the patch?** We designed it for resource-constrained training setups where both conditions apply.

1. You want to reserve training GPU memory for the policy model by moving the index and encoder off those GPUs.
2. You have a spare, less powerful machine with enough VRAM and host RAM to run retrieval separately.

[One A100 40GB](#one-a100-40gb) · [Two GPUs](#two-gpus) · [SSH tunnel](#connect-from-the-training-host)

Check the retrieval host's RAM capacity as well. The server process used up to **61.26 GiB of host RAM** while loading the full index. Leave additional space for the OS and other processes.

#### Install dependencies on the retrieval host

Following [Search-R1's setup](https://github.com/PeterGriffinJin/Search-R1#retriever-environment-optional), create a separate Conda environment for retrieval. We tested on Linux with Python 3.10.19 and CUDA 12.1. The commands pin NumPy and MKL to the versions used in our tests. Pyserini is optional for dense retrieval.

```bash
conda create -n retriever python=3.10 -y
conda activate retriever
conda install -c pytorch -c nvidia -y \
  pytorch=2.4.0 torchvision=0.19.0 torchaudio=2.4.0 pytorch-cuda=12.1 \
  faiss-gpu=1.8.0 numpy=1.26.4 mkl=2023.1.0
python -m pip install transformers==5.5.3 datasets==4.8.4 huggingface_hub==1.10.1 \
  fastapi==0.135.3 uvicorn==0.44.0 pydantic==2.12.5 requests==2.33.1
# Optional for BM25 only
# python -m pip install pyserini==1.2.0
```

#### Deploy the remote dense retriever

**Apply the patch.** From the Q-BIT root on the retrieval host, clone Search-R1 and check out the tested revision.

```bash
export QBIT_ROOT="$PWD"
git clone https://github.com/PeterGriffinJin/Search-R1.git "$HOME/Search-R1-qbit"
cd "$HOME/Search-R1-qbit"
git checkout --detach 598e61bd1d36895726d28a8d06b3a15bed19f5d3
git apply --check "$QBIT_ROOT/retriever/search-r1.patch"
git apply "$QBIT_ROOT/retriever/search-r1.patch"
```

[Search-R1's original implementation](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/search_r1/search/retrieval_server.py#L210-L215) already shards the index and stores GPU vectors in FP16. Our [patch](retriever/search-r1.patch) lets you select the GPUs and set the FAISS temporary memory reservation on each device before loading the shards. It also makes the server address and port configurable. The launcher binds to loopback by default.

**Prepare the index and corpus.** If you already have the [E5 Flat index](https://huggingface.co/datasets/PeterJinGo/wiki-18-e5-index) and [Wikipedia corpus](https://huggingface.co/datasets/PeterJinGo/wiki-18-corpus), point `RETRIEVER_DATA_DIR` at their directory and skip this block. For a fresh download, use an empty directory with space for the parts, the joined index, the corpus and the dataset cache.

```bash
export RETRIEVER_DATA_DIR="$PWD/savepath"
mkdir -p "$RETRIEVER_DATA_DIR"
python scripts/download.py --save_path "$RETRIEVER_DATA_DIR"
cat "$RETRIEVER_DATA_DIR/part_aa" "$RETRIEVER_DATA_DIR/part_ab" > "$RETRIEVER_DATA_DIR/e5_Flat.index"
gzip -dc "$RETRIEVER_DATA_DIR/wiki-18.jsonl.gz" > "$RETRIEVER_DATA_DIR/wiki-18.jsonl"
```

In the patched Search-R1 checkout, choose one of the configurations below. The IDs in `FAISS_GPU_IDS` are relative to `CUDA_VISIBLE_DEVICES`. To load the encoder from disk, set `RETRIEVER_MODEL` to a local copy of [intfloat/e5-base-v2](https://huggingface.co/intfloat/e5-base-v2).

#### One A100 40GB

**Why does a 40 GB A100 run out of memory during loading even though it can hold all the vectors?**

When the original Search-R1 retriever loads the full E5 Flat index on one 40 GB A100, the [**FAISS 1.8.0 single-GPU loader**](https://github.com/facebookresearch/faiss/blob/v1.8.0/faiss/gpu/GpuCloner.cpp#L403-L422) requests **60.13 GiB** in one allocation for all FP32 vectors before converting them to FP16. This allocation exceeds the GPU's capacity and triggers an out-of-memory (OOM) error.

The index contains 21,015,324 vectors of dimension 768. Each element takes 4 bytes in FP32 and 2 bytes in FP16.

- FP32 vectors during loading take `21,015,324 × 768 × 4 ÷ 2³⁰` ≈ **60.13 GiB**.
- FP16 vectors after conversion take `21,015,324 × 768 × 2 ÷ 2³⁰` ≈ **30.06 GiB**.

**All FP16 vectors fit on a single 40 GB A100.** To avoid staging the entire FP32 input on the GPU, the patch reads 200,000 vectors at a time by default, converts each block to FP16 and stores the blocks in corpus order. FAISS searches them sequentially on the same GPU and merges their top-k results while preserving global document IDs.

```bash
conda activate retriever
export FAISS_GPU_IDS=0
export FAISS_ADD_BATCH_SIZE=200000
export FAISS_TEMP_MEM_MB=256
export RETRIEVER_PORT=28001
bash retrieval_launch.sh
```

On a managed cluster, keep the scheduler’s `CUDA_VISIBLE_DEVICES` setting. Here `0` selects the first visible GPU. `FAISS_ADD_BATCH_SIZE` sets the number of vectors per load operation, independently of the query batch size. Smaller blocks reduce the size of each transfer, but the final index still occupies the same amount of vector storage.

These estimates cover vector storage alone. Allow additional GPU memory for the encoder, index metadata and search workspace. The host still loads the full CPU index. We tested all vectors in two separate passes on one RTX 4090. We have yet to measure peak VRAM for the full service on a single 40 GB A100.

#### Two GPUs

Selecting two GPUs keeps the FAISS multi-GPU sharding path. The example below is for a dedicated two-GPU host. If the scheduler already assigned two GPUs, keep its `CUDA_VISIBLE_DEVICES` value.

```bash
conda activate retriever
export CUDA_VISIBLE_DEVICES=0,1
export FAISS_GPU_IDS=0,1
export FAISS_TEMP_MEM_MB=256
export RETRIEVER_PORT=28001
bash retrieval_launch.sh
```

#### Connect from the training host

Open a separate terminal on the **training host** and replace `user@retrieval-host` with your SSH destination. This forwards local port `8000` to port `28001` on the retrieval host. Keep the tunnel open during training.

```bash
ssh -N -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L 127.0.0.1:8000:127.0.0.1:28001 user@retrieval-host
```

The following request uses [Search-R1's API format](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/search_r1/llm_agent/generation.py#L450-L470).

```bash
curl -fsS http://127.0.0.1:8000/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"queries":["Who wrote Pride and Prejudice?"],"topk":3,"return_scores":true}'
```

The `result` array contains one group of ranked documents per input query, in query order. Read the title and passage from `document.contents` and the retrieval score from `score`.

#### Memory use and retrieval speed

Taking [Search-R1's retrieval settings](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/train_grpo.sh#L80-L81) as an example, we requested three documents and their scores per query (`topk=3`, `return_scores=true`). The [QA results](#results) below use a separate evaluation protocol with 16 visible documents per search.

We tested on two 24 GB RTX 4090s. The FAISS Flat index holds 21,015,324 vectors of dimension 768 in FP16 shards across both GPUs. GPU 0 also runs the E5 encoder in FP16. With the model and processed corpus cached, the patched service took **79.15 seconds** from launch to API readiness. At startup, it loads the 60.13 GiB index into host RAM before copying the shards to the GPUs.

**Memory figures cover only the retrieval server process.** We sampled per-process VRAM and resident host memory (RSS) approximately every 20 ms. Idle rows show 10-second medians. Other rows show observed peaks per column, including warm-up requests.

| Phase | GPU 0 (MiB) | GPU 1 (MiB) | Host RAM (GiB) |
| --- | ---: | ---: | ---: |
| Startup | 16,666 | 16,126 | 61.26 |
| Idle before first search | 16,666 | 16,088 | 2.65 |
| 1 query per request | 16,682 | 16,090 | 3.02 |
| 64 queries per request | 16,678 | 16,218 | 3.12 |
| 512 queries per request | 18,598 | 18,138 | 3.13 |
| Idle after search | 16,550 | 16,090 | 3.13 |

**Dual-GPU startup memory.** [FAISS 1.8.0](https://github.com/facebookresearch/faiss/blob/v1.8.0/faiss/gpu/StandardGpuResources.cpp#L50-L57) reserves [1,536 MiB of temporary workspace](https://github.com/facebookresearch/faiss/blob/v1.8.0/faiss/gpu/StandardGpuResources.cpp#L175-L202) by default on GPUs with more than 8 GiB of VRAM. Search-R1 inherits this value from [FAISS's multi-GPU helper](https://github.com/facebookresearch/faiss/blob/v1.8.0/faiss/python/gpu_wrappers.py#L36-L55). The upstream retriever ran successfully on both RTX 4090s. Reducing the reservation to 256 MiB lowered peak startup VRAM by **1.25 GiB per GPU**.

| Same full index | GPU 0 startup peak | GPU 1 startup peak |
| --- | ---: | ---: |
| Search-R1 with upstream retrieval logic | 17,946 MiB | 17,406 MiB |
| Q-BIT patch (`FAISS_TEMP_MEM_MB=256`) | 16,666 MiB | 16,126 MiB |

**Retrieval speed.** A single client issued one request at a time. Local measurements use loopback on the retrieval host. SSH measurements include network transfer from a separate client. Mean request latency includes query encoding, search, passage lookup, transfer and JSON decoding. Throughput counts individual queries per second.

| Queries per request | Local latency | Local queries/s | SSH latency | SSH queries/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 50.14 ms | 19.95 | 63.15 ms | 15.84 |
| 64 | 77.38 ms | 827.10 | 108.17 ms | 591.66 |
| 512 | 350.74 ms | 1,459.75 | 427.57 ms | 1,197.46 |

### 3. Training environment

#### 1. Set the retriever URL

For example, in [Search-R1's training script](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/train_grpo.sh#L80-L81), set `retriever.url` to `http://127.0.0.1:8000/retrieve` and choose the number of documents per query with `retriever.topk`.

#### 2. Create the training environment

#### 3. Schedule training with Slurm (optional)

<details>
<summary><strong>Slurm job examples</strong></summary>

See the [single-node](slurm/single-node.slurm) and [multi-node](slurm/multi-node.slurm) Slurm scripts.

**Job status and logs**

```bash
squeue -u "$USER"
sacct -j "$JOB_ID" --format=JobID,State,ExitCode,Elapsed
tail -F "slurm-${JOB_ID}.out" "slurm-${JOB_ID}.err"
```

For Search-R1 or Q-BIT, replace the command under `# 5. Training`. If you use SSH forwarding, [test the retriever](#connect-from-the-training-host) on each node that sends queries.

</details>

<details>
<summary><strong>20 Lessons from Our Cluster Training Runs</strong></summary>

| Item | Configuration |
| --- | --- |
| System | CentOS Linux 7.9.2009, x86_64, Linux 3.10.0-1160.119.1.el7, glibc 2.17 |
| System defaults | GCC 4.8.5, Python 2.7.5 |

**1.** Run `source ~/.bashrc` to refresh your environment after installation.

**2.** If a copied script fails, **retype suspicious spaces** and check for Windows line endings or spaces after a trailing backslash.

**3.** If **GPU counts disagree** on an NVIDIA job, clear conflicting AMD settings with `unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES`. If the launcher already assigns GPUs per worker, use `export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1` to keep Ray from changing the mapping.

**4.** If **Ray or vLLM hits process or file limits**, check the hard limits with `ulimit -Hu` and `ulimit -Hn` (65,535 and 4,096 on this cluster). Raise the soft limits before Ray starts on each node.

```bash
ulimit -Su "$(ulimit -Hu)"
ulimit -Sn "$(ulimit -Hn)"
```

**5.** To avoid **Triton cache conflicts**, give each job and node its own cache before starting Ray. If an old cache causes errors, move it aside once all jobs using it have stopped.

```bash
export TRITON_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/triton_cache_${SLURM_JOB_ID}_${SLURM_NODEID}"
mkdir -p "$TRITON_CACHE_DIR"
```

**6.** If the topology shows `NV18` but NCCL reports `P2P is disabled between NVLINK connected GPUs`, check **GPU P2P access** in both directions for the affected pair.

**7.** **Stay on one node when memory permits.** On this A100 cluster, 100 Gb/s between nodes meant at most 12.5 GB/s, about 2% of a 500–600 GB/s GPU interconnect. With at most 160 GB of GPU memory per node, 8B PPO was a tight fit. Under heavy communication overhead, estimated throughput fell to 10% of the usual rate.

**8.** For **slow training steps**, check `timing_s/update_actor` and `perf/mfu/actor`. In the example log, the actor update took about 69 seconds and MFU was 2%–3%, compared with a reference range of 30%–50%.

**9.** For **FSDP**, try GPU counts that are powers of two and check that the mini-batch divides evenly across data-parallel ranks. On this cluster, five GPUs ran slower than four, and seven ran about 20% slower than eight.

**10.** On slow links, **use rollout TP = 1** if the model fits. TP = 2 took 2–3 times as long on this cluster. To keep a full policy replica on each GPU, also set the actor shard group size to 1. Replicas still synchronize gradients.

```text
actor_rollout_ref.rollout.tensor_model_parallel_size=1
actor_rollout_ref.actor.fsdp_config.fsdp_size=1
```

**11.** **Increase rollout volume** if the retriever can keep up. Generation skips the backward pass, so try raising `actor_rollout_ref.rollout.n` from 2 or 4 to 8 or 16.

**12.** **Use gradient accumulation.** A larger `train_batch_size` can reduce calls to `update_actor` for a fixed dataset. If GPU memory is tight, reduce the microbatch and defer gradient synchronization until accumulation finishes.

```text
data.train_batch_size=1024
actor_rollout_ref.actor.ppo_mini_batch_size=64
actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4
```

<details>
<summary><strong>13–20. Installing packages on older systems (CentOS 7 and glibc 2.17)</strong></summary>

**13.** If CentOS 7 reports `Installer requires GLIBC >=2.28, but system has 2.17`, use **binary search** on the [Miniconda archive](https://repo.anaconda.com/miniconda/) by release date. The newest working Python 3.10 build found this way was [25.3.1-1 for Linux x86_64](https://repo.anaconda.com/miniconda/Miniconda3-py310_25.3.1-1-Linux-x86_64.sh).

**14.** For **Conda cache conflicts**, use a private directory. Choose `/tmp/$USER/conda_pkgs_temp` for temporary storage or the following path for a persistent cache.

```bash
export CONDA_PKGS_DIRS="$HOME/tmp/conda_pkgs_temp"
mkdir -p "$CONDA_PKGS_DIRS"
```

**15.** If **Conda reports a lock**, wait for all installs to finish. Remove only stale `*.lock` files in your own package cache and its `cache/` subdirectory, then run `conda clean -i`.

**16.** For **`conda-libmamba-solver` errors** caused by compiler conflicts, install GCC and G++ 12.2 in Conda. Unload the conflicting module and remove its startup line from `~/.bashrc`.

```bash
CONDA_NO_PLUGINS=true CONDA_SOLVER=classic conda install -n base -c conda-forge gcc=12.2.0 gxx=12.2.0
# module unload compiler/gnu/12.2.0
source ~/.bashrc
```

For a `GLIBCXX` error, check the library target with `readlink -f "$HOME/miniconda3/lib/libstdc++.so.6"`. The example below applies only to a personal Miniconda installation with a compatible `libstdc++.so.6.0.34` already present. Back up the old link before changing it.

```bash
(
    set -e
    cd "$HOME/miniconda3/lib"
    test -O .
    test -L libstdc++.so.6
    test -f libstdc++.so.6.0.34
    backup="libstdc++.so.6.bak.$(date +%s)"
    test ! -e "$backup" && test ! -L "$backup" || exit 1
    cp -P libstdc++.so.6 "$backup"
    ln -sf libstdc++.so.6.0.34 libstdc++.so.6
    ls -l libstdc++*
    printf 'Backup: %s\n' "$backup"
)
```

**17.** If **pip builds fail with GCC 4.8.5**, load a compatible compiler before installing. Use GCC 12.2 with CUDA 12.1.

```bash
conda deactivate
module load compiler/gnu/12.2.0
module load compiler/cuda/12.1
conda activate "$CONDA_ENV"
export CC="$(command -v gcc)"
export CXX="$(command -v g++)"
python -m pip install "$PACKAGE"
```

For environments that support GCC 14.3, you can add the following to your shell startup file.

```bash
module load compiler/gnu/14.3.0
export CC="$(command -v gcc)"
export CXX="$(command -v g++)"
```

**18.** If a package needs **Rust**, install it with [rustup](https://sh.rustup.rs) and run `source "$HOME/.cargo/env"` in the current shell.

**19.** Use Conda for **pandas 2.3.3 and similar packages** to avoid repeated build failures with pip.

**20.** Use **PEFT 0.17.1** on this setup. Version 0.18 causes errors. If Megatron fails to install, use **FSDP**.

</details>

</details>


## Results

With 16 visible documents per search and up to five search turns, Q-BIT ranks first on **six of seven benchmarks**. The table reports end-to-end exact match (EM, %). Each benchmark contributes equally to the **52.53** macro-average.

<div align="center">

| <sub>Method</sub> | <sub>NQ</sub> | <sub>HotpotQA</sub> | <sub>TriviaQA</sub> | <sub>2Wiki</sub> | <sub>MuSiQue</sub> | <sub>Bamboogle</sub> | <sub>PopQA</sub> | <sub>Average</sub> |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| <sub>Base (CoT)</sub> | <sub>15.14</sub> | <sub>13.77</sub> | <sub>37.10</sub> | <sub>19.00</sub> | <sub>5.82</sub> | <sub>11.20</sub> | <sub>14.60</sub> | <sub>16.66</sub> |
| <sub>CoT+RAG</sub> | <sub>39.25</sub> | <sub>27.15</sub> | <sub>60.52</sub> | <sub>24.28</sub> | <sub>9.17</sub> | <sub>14.80</sub> | <sub>45.63</sub> | <sub>31.54</sub> |
| <sub>Search-o1</sub> | <sub>34.57</sub> | <sub>32.11</sub> | <sub>59.42</sub> | <sub>38.32</sub> | <sub>13.66</sub> | <sub>46.40</sub> | <sub>43.27</sub> | <sub>38.25</sub> |
| <sub>Search-R1</sub> | <sub>42.74</sub> | <sub>50.39</sub> | <sub>59.06</sub> | <sub>40.71</sub> | <sub>21.45</sub> | <sub>54.40</sub> | <sub>42.69</sub> | <sub>44.49</sub> |
| <sub>R1-Searcher</sub> | <sub>39.85</sub> | <sub>44.68</sub> | <sub>59.88</sub> | <sub>44.83</sub> | <sub>19.51</sub> | <sub>60.00</sub> | <sub>48.43</sub> | <sub>45.31</sub> |
| <sub>TR-GRPO</sub> | <sub>44.84</sub> | <sub>47.30</sub> | <sub>62.28</sub> | <sub>39.49</sub> | <sub>16.28</sub> | <sub>47.60</sub> | <sub>46.29</sub> | <sub>43.44</sub> |
| <sub>GiGPO</sub> | <sub>46.20</sub> | <sub>43.68</sub> | <sub>64.21</sub> | <sub>46.08</sub> | <sub>19.74</sub> | <sub>**64.00**</sub> | <sub>43.55</sub> | <sub>46.78</sub> |
| <sub>IGPO</sub> | <sub>51.05</sub> | <sub>50.10</sub> | <sub>65.25</sub> | <sub>50.23</sub> | <sub>21.20</sub> | <sub>61.60</sub> | <sub>46.38</sub> | <sub>49.40</sub> |
| <sub>IG-Search</sub> | <sub>51.22</sub> | <sub>50.04</sub> | <sub>72.26</sub> | <sub>48.91</sub> | <sub>23.24</sub> | <sub>57.40</sub> | <sub>49.32</sub> | <sub>50.34</sub> |
| <sub>**Q-BIT**</sub> | <sub>**52.77**</sub> | <sub>**51.49**</sub> | <sub>**74.41**</sub> | <sub>**50.62**</sub> | <sub>**23.89**</sub> | <sub>62.40</sub> | <sub>**52.10**</sub> | <sub>**52.53**</sub> |

</div>

## Citation

Stay tuned for the arXiv preprint and BibTeX entry!

## Acknowledgments

### Open-Source Projects

We thank the teams behind [Search-R1](https://github.com/PeterGriffinJin/Search-R1), [GiGPO](https://github.com/langfengQ/verl-agent), and [IGPO](https://github.com/GuoqingWang1/IGPO) for sharing their implementations. Their work helped us develop Q-BIT.

### AI Assistance

We began these experiments in early 2026, when AI tools had limited ability to troubleshoot training infrastructure. Our team handled most setup and debugging manually. We used AI tools at three stages.

- **Environment compatibility and troubleshooting.** Cursor (Auto mode), ChatGPT (GPT-5.2, free tier) and DeepSeek (DeepSeek-V3.2) helped us resolve environment issues.
- **Code and data anonymization.** We used Codex (GPT-5.5) to help anonymize the code and data.
- **Repository maintenance.** We used Codex (GPT-6 Sol/Astra) for this round of repository updates and maintenance.

## License

The Apache License 2.0 in [LICENSE](LICENSE) applies to the original Q-BIT source code. Third-party components retain their respective licenses and attribution notices. See [NOTICE](NOTICE) for upstream credits.

The code license does not grant rights to the paper, datasets, retrieval corpus or model weights. Consult the terms provided with each resource.
