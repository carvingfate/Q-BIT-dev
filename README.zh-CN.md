# Q-BIT

[English](./README.md) | **简体中文**

**Q-BIT：通过观测瓶颈打破搜索智能体强化学习中的宽泛检索捷径**  
华东师范大学

Liang Shan\*, Guoqing Wang\*, Wen Wu<sup>✉︎</sup>, Jingqi Huang, Zhuo Wang, Qingshan Liu, Liang He

[研究动机](#研究动机) · [方法原理](#方法原理) · [项目特色](#项目特色) · [安装与部署](#安装与部署) · [实验结果](#实验结果) · [引用](#引用) · [致谢](#致谢)

## 研究动机

**如果两条查询都能让模型答对，搜索智能体该如何学会选择更有效的那一条？**

在下面这道 HotpotQA 题目中，智能体已经确定题中提到的棒球运动员是 Barry Bonds，接下来要找出哪家电视网播出了他的真人秀。只搜索 `Barry Bonds` 时，介绍这档节目的词条《Bonds on Bonds》排在**第 16 位**。把真人秀这条线索加入查询后，同一篇词条就排到了**第 1 位**。

<p align="center">
  <a href="assets/example.png"><img src="assets/example.png" width="400" alt="HotpotQA 示例。宽泛查询将《Bonds on Bonds》排在第 16 位，具体查询将其排在第 1 位。两条查询的最终答案奖励都是 1。"></a>
</p>

当全部 16 篇文档都可见时，阅读能力较强的模型可以从任一列表中找到答案，**两条查询的最终答案奖励都是 1**。如果模型只能看到第一条结果，宽泛查询返回的是人物传记，具体查询返回的则是介绍这档节目的词条。

这就是**宽泛检索捷径**。只要两次都答对，最终答案奖励就无法体现提前找到证据的价值。智能体因此可能学会依赖模型从大量文档中筛选答案。

**查询瓶颈干预训练（Query Bottleneck Intervention Training，Q-BIT）** 在训练时改变智能体能看到的排名靠前的文档数量。在这个例子中，无论检索带宽多小，第 1 位的证据始终可见。第 16 位的证据只有在全带宽下才可见。Q-BIT 衡量这些可见证据对预测正确答案的帮助，并据此奖励检索到它们的查询。

## 方法原理

1. **限制智能体可见的检索结果。** 智能体发出查询后，采样带宽 $B$。保留排名前 $B$ 的文档，按原始检索顺序放入随机选出的展示位置，其余位置用干扰文档填充。智能体根据这份观测做出下一步决策。
2. **衡量证据的价值。** 冻结参数的评估器在两种上下文中分别为标准答案打分。第一种在指定位置展示检索到的文档，第二种将这些文档替换为匹配的填充文档。两次评分的平均对数似然之差即为查询效用。
3. **将奖励分配给相应的查询。** 从当前搜索步开始，累积到轨迹结束为止的查询效用，再对同一步仍在发出查询的组内轨迹进行回报归一化。将得到的优势值加到对应的查询 token 上。策略生成的所有 token 仍然获得最终答案对应的优势值。
4. **自适应调整带宽。** 均匀采样预热结束后，调度器会更频繁地抽取当前策略表现较弱的带宽。调度使用校准后的效用分数，查询回报则使用原始效用。

## 项目特色

- **通过 SSH 远程调用稠密检索服务。** 把 E5 编码器和 FAISS 索引部署到另一台机器上，训练卡就能把这部分显存留给策略模型。训练端仍通过 Search-R1 原有的 HTTP 接口发起查询。

  **[单张 A100 40GB](#单张-a100-40gb) 分块加载。** 我们的[检索补丁](retriever/search-r1.patch)在加载 E5 Flat 索引时，默认每次读取 200,000 条向量并逐块转换为 FP16，避免启动时一次性申请 **60.13 GiB** 显存。完整索引的 FP16 向量本身约占 **30.06 GiB**。

  **[双卡 RTX 4090](#双卡分片) 实测。** 我们在两张卡上运行了覆盖 **21,015,324 个段落**的完整 Wikipedia 2018 E5 Flat 索引。通过 SSH 检索时，单条查询平均耗时 **63.15 毫秒**，每批 64 条时吞吐量约为 **592 条/秒**，均包含网络传输时间。

  调整 FAISS 临时显存预留量后，每张卡的启动峰值降低了 **1.25 GiB**。GPU 0 和 GPU 1 的启动峰值分别为 **16.28 GiB 和 15.75 GiB**，预热后空闲时分别为 **16.16 GiB 和 15.71 GiB**。详见[部署步骤](#2-检索环境)和[实测数据](#显存内存与检索速度)。

- **Bug 修复。** 我们修复了 [**verl-agent #252**](https://github.com/langfengQ/verl-agent/issues/252) 中描述的 WebShop 索引问题。此前，即使用 `setup.sh -d all` 下载了全量数据，WebShop 仍只用默认的 1,000 条样本构建索引。我们还修复了其他小问题，包括 Search-R1 检索接口在 `return_scores=false` 时仍尝试解包分数的问题。

- **Qwen3 与 Qwen3.5 支持。** 在官方 [**Search-R1**](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/train_grpo.sh) 仓库的训练脚本中，列出的 Qwen 系列模型最高为 Qwen2.5。我们在此基础上增加了对 Qwen3 与 Qwen3.5 的支持。

- **面向低带宽集群的多机多卡训练优化。** 一些高校集群的节点间通信依赖传统以太网。我们为 Search-R1、verl-agent 等框架开发了环境兼容与分布式训练优化方案。显存允许时，每张 GPU 保留一份完整的策略模型权重，独立生成搜索轨迹（rollout），减少生成阶段的跨卡通信。训练更新时，各副本仍同步梯度。在通信开销占主导的极端情况下，我们估计训练速度有望接近原来的 **10 倍**。

## 安装与部署

[1. 数据集](#1-数据集) · [2. 检索环境](#2-检索环境) · [3. 训练环境](#3-训练环境)

### 1. 数据集

[Search-R1](https://github.com/PeterGriffinJin/Search-R1) 发布的训练集和评测集可从 [Hugging Face](https://huggingface.co/datasets/PeterJinGo/nq_hotpotqa_train) 下载。

我们还在 [Google Drive](https://drive.google.com/drive/folders/19MbhG0QyiWMdqaTDx5F_kyR-GMzdaRJD) 提供了更完整的七个基准数据集，按数据集名称和数据划分整理。后续新增的训练集或测试集也会发布到同一文件夹。

### 2. 检索环境

我们的检索环境基于 [Search-R1 原仓库](https://github.com/PeterGriffinJin/Search-R1) 的检索服务搭建。如果你不打算使用 GPU 加速检索，或者不需要单独的检索机，直接参考 [Search-R1 的检索部署指南](https://github.com/PeterGriffinJin/Search-R1/blob/main/docs/retriever.md) 即可，无需应用下方补丁。

**什么时候适合用这个补丁？** 这个补丁适合训练资源有限、同时满足以下两个条件的场景。

1. 训练卡显存紧张，希望把显存留给策略模型，避免检索索引和编码器占用训练卡。
2. 手边有一台算力较弱的备用机器，显存和主机内存足以容纳检索服务，可以专门承担检索任务。

[单张 A100 40GB](#单张-a100-40gb) · [双卡分片](#双卡分片) · [SSH 连接](#从训练机连接检索服务)

选择检索机时也要考虑主机内存。加载完整索引时，检索服务进程的主机内存峰值为 **61.26 GiB**，还要为操作系统和其他进程留出空间。

#### 在检索机上安装依赖

参考 [Search-R1 的环境配置](https://github.com/PeterGriffinJin/Search-R1#retriever-environment-optional)，为检索服务单独创建 Conda 环境。实测环境为 Linux、Python 3.10.19 和 CUDA 12.1。以下命令固定了实测所用的 NumPy 和 MKL 版本。只做稠密检索时可以跳过 Pyserini。

```bash
conda create -n retriever python=3.10 -y
conda activate retriever
conda install -c pytorch -c nvidia -y \
  pytorch=2.4.0 torchvision=0.19.0 torchaudio=2.4.0 pytorch-cuda=12.1 \
  faiss-gpu=1.8.0 numpy=1.26.4 mkl=2023.1.0
python -m pip install transformers==5.5.3 datasets==4.8.4 huggingface_hub==1.10.1 \
  fastapi==0.135.3 uvicorn==0.44.0 pydantic==2.12.5 requests==2.33.1
# 仅使用 BM25 时需要安装 Pyserini
# python -m pip install pyserini==1.2.0
```

#### 部署远程稠密检索服务

**应用补丁。** 在检索机的 Q-BIT 仓库根目录执行以下命令，克隆 Search-R1 并切换到经过测试的版本。

```bash
export QBIT_ROOT="$PWD"
git clone https://github.com/PeterGriffinJin/Search-R1.git "$HOME/Search-R1-qbit"
cd "$HOME/Search-R1-qbit"
git checkout --detach 598e61bd1d36895726d28a8d06b3a15bed19f5d3
git apply --check "$QBIT_ROOT/retriever/search-r1.patch"
git apply "$QBIT_ROOT/retriever/search-r1.patch"
```

[Search-R1 的原始实现](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/search_r1/search/retrieval_server.py#L210-L215) 已支持索引分片和 FP16 存储。我们的[补丁](retriever/search-r1.patch)允许指定参与检索的 GPU，并在加载分片前为每张卡设置 FAISS 临时显存预留量。补丁还允许配置监听地址和端口，启动脚本默认只监听本机回环地址。

**准备检索索引和语料。** 如果已有 [E5 Flat 索引](https://huggingface.co/datasets/PeterJinGo/wiki-18-e5-index)和[维基百科语料](https://huggingface.co/datasets/PeterJinGo/wiki-18-corpus)，将 `RETRIEVER_DATA_DIR` 指向两者所在目录，即可跳过下载。首次下载请使用空目录，为分片、合并后的索引、语料和数据集缓存预留磁盘空间。

```bash
export RETRIEVER_DATA_DIR="$PWD/savepath"
mkdir -p "$RETRIEVER_DATA_DIR"
python scripts/download.py --save_path "$RETRIEVER_DATA_DIR"
cat "$RETRIEVER_DATA_DIR/part_aa" "$RETRIEVER_DATA_DIR/part_ab" > "$RETRIEVER_DATA_DIR/e5_Flat.index"
gzip -dc "$RETRIEVER_DATA_DIR/wiki-18.jsonl.gz" > "$RETRIEVER_DATA_DIR/wiki-18.jsonl"
```

在已应用补丁的 Search-R1 目录中，按硬件配置选择以下一种方式启动服务。`FAISS_GPU_IDS` 使用相对于 `CUDA_VISIBLE_DEVICES` 的逻辑编号。如需使用本地编码器，可将 `RETRIEVER_MODEL` 设为 [intfloat/e5-base-v2](https://huggingface.co/intfloat/e5-base-v2) 的本地目录。

#### 单张 A100 40GB

**为什么单张 A100-40G 能存下全部向量，加载时却会 OOM？**

在单张 A100-40G 上使用原版 Search-R1 加载完整的 E5 Flat 索引时，[**FAISS 1.8.0 的原生单卡加载路径**](https://github.com/facebookresearch/faiss/blob/v1.8.0/faiss/gpu/GpuCloner.cpp#L403-L422)会在转换为 FP16 前一次性为全部 FP32 向量申请 **60.13 GiB** 显存。这笔申请超过了单卡容量，会触发显存不足（OOM）错误。

完整索引包含 21,015,324 条 768 维向量。FP32 每个元素占 4 字节，FP16 只占 2 字节。

- 加载时的 FP32 向量占用 `21,015,324 × 768 × 4 ÷ 2³⁰` ≈ **60.13 GiB**。
- 转换后的 FP16 向量占用 `21,015,324 × 768 × 2 ÷ 2³⁰` ≈ **30.06 GiB**。

因此，**单张 A100-40G 的显存足以容纳全部 FP16 向量**。为了避免加载时整批搬入 FP32 向量，补丁默认每次读取 200,000 条向量，逐块转换为 FP16 并按原顺序存储。检索时，FAISS 在同一张卡上依次搜索各块，合并得到全局 Top-k，并保留原始文档编号。

```bash
conda activate retriever
export FAISS_GPU_IDS=0
export FAISS_ADD_BATCH_SIZE=200000
export FAISS_TEMP_MEM_MB=256
export RETRIEVER_PORT=28001
bash retrieval_launch.sh
```

在调度系统中保留作业分配的 `CUDA_VISIBLE_DEVICES`，上例中的 `0` 表示第一张可见卡。`FAISS_ADD_BATCH_SIZE` 控制加载时每块的向量数，和查询批量无关。减小它可降低单次传输的开销，但不会缩小最终索引。

上述估算只计算向量本身。编码器、索引元数据和检索工作区还会占用显存，主机内存也需容纳完整的 CPU 索引。我们已在单张 RTX 4090 上分两轮验证全部向量，尚未在单张 A100-40G 上实测完整服务的显存峰值。

#### 双卡分片

选择两张 GPU 时，沿用 FAISS 多卡分片路径。以下示例适用于独立的双卡检索机。若调度器已分配两张 GPU，请保留它设置的 `CUDA_VISIBLE_DEVICES`。

```bash
conda activate retriever
export CUDA_VISIBLE_DEVICES=0,1
export FAISS_GPU_IDS=0,1
export FAISS_TEMP_MEM_MB=256
export RETRIEVER_PORT=28001
bash retrieval_launch.sh
```

#### 从训练机连接检索服务

在**训练机**上另开一个终端，将 `user@retrieval-host` 换成检索机的 SSH 用户名和地址。以下命令把训练机的本地端口 `8000` 转发到检索机的 `28001` 端口。训练期间保持隧道运行。

```bash
ssh -N -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L 127.0.0.1:8000:127.0.0.1:28001 user@retrieval-host
```

以下请求沿用 [Search-R1 的接口格式](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/search_r1/llm_agent/generation.py#L450-L470)。

```bash
curl -fsS http://127.0.0.1:8000/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"queries":["Who wrote Pride and Prejudice?"],"topk":3,"return_scores":true}'
```

返回值 `result` 按输入查询的顺序分组，每组包含按得分排序的文档。通过 `document.contents` 读取标题和正文，通过 `score` 读取检索分数。

#### 显存、内存与检索速度

以 [Search-R1 的检索设置](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/train_grpo.sh#L80-L81) 为例，每条查询返回 3 篇文档及其分数（`topk=3`、`return_scores=true`）。下方[问答实验](#实验结果)采用另一套评测设置，每次检索展示 16 篇文档。

实测使用两张 24 GB 的 RTX 4090。FAISS Flat 索引包含 21,015,324 条 768 维向量，以 FP16 分片存储在两张卡上。GPU 0 还运行 FP16 的 E5 编码器。模型和语料已有缓存，从启动补丁版服务到接口就绪耗时 **79.15 秒**。启动时需先将 60.13 GiB 的索引读入主机内存，再把分片复制到 GPU。

**以下只统计检索服务进程的开销。** 显存和主机常驻内存（RSS）约每 20 毫秒采样一次。空闲行取 10 秒内的中位数，其余各行取各列的实测峰值，包含预热请求。

| 阶段 | GPU 0 (MiB) | GPU 1 (MiB) | 主机内存 (GiB) |
| --- | ---: | ---: | ---: |
| 启动 | 16,666 | 16,126 | 61.26 |
| 首次检索前空闲 | 16,666 | 16,088 | 2.65 |
| 每次请求 1 条查询 | 16,682 | 16,090 | 3.02 |
| 每次请求 64 条查询 | 16,678 | 16,218 | 3.12 |
| 每次请求 512 条查询 | 18,598 | 18,138 | 3.13 |
| 检索后空闲 | 16,550 | 16,090 | 3.13 |

**双卡启动显存。** [FAISS 1.8.0](https://github.com/facebookresearch/faiss/blob/v1.8.0/faiss/gpu/StandardGpuResources.cpp#L50-L57) 在显存超过 8 GiB 的 GPU 上默认预留 [1,536 MiB 临时工作区](https://github.com/facebookresearch/faiss/blob/v1.8.0/faiss/gpu/StandardGpuResources.cpp#L175-L202)。Search-R1 沿用 [FAISS 的多卡接口](https://github.com/facebookresearch/faiss/blob/v1.8.0/faiss/python/gpu_wrappers.py#L36-L55)提供的默认值。在这两张 RTX 4090 上，原版可以正常检索。将每卡预留量调至 256 MiB 后，每张卡的启动峰值降低了 **1.25 GiB**。

| 同一份完整索引 | GPU 0 启动峰值 | GPU 1 启动峰值 |
| --- | ---: | ---: |
| Search-R1 原版检索逻辑 | 17,946 MiB | 17,406 MiB |
| Q-BIT 补丁（`FAISS_TEMP_MEM_MB=256`） | 16,666 MiB | 16,126 MiB |

**检索速度。** 一个客户端逐次发送请求。本机列表示在检索机上直接调用服务，SSH 列包含另一台机器经隧道传输的时间。延迟是每次请求的平均耗时，涵盖查询编码、向量检索、文档读取、传输和 JSON 解码。吞吐量按每秒处理的查询条数计算。

| 每次请求的查询数 | 本机延迟 | 本机吞吐量（条/秒） | SSH 延迟 | SSH 吞吐量（条/秒） |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 50.14 ms | 19.95 | 63.15 ms | 15.84 |
| 64 | 77.38 ms | 827.10 | 108.17 ms | 591.66 |
| 512 | 350.74 ms | 1,459.75 | 427.57 ms | 1,197.46 |

### 3. 训练环境

#### 1. 应用检索 URL

以 [Search-R1 的训练脚本](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/train_grpo.sh#L80-L81) 为例，将 `retriever.url` 设为 `http://127.0.0.1:8000/retrieve`，通过 `retriever.topk` 指定每条查询返回的文档数。

#### 2. 创建训练环境

#### 3. 通过 Slurm 脚本实现调度（可选）

<details>
<summary><strong>Slurm 作业参考</strong></summary>

单节点和多节点作业分别见 [single-node.slurm](slurm/single-node.slurm) 和 [multi-node.slurm](slurm/multi-node.slurm)。

**查看作业状态和日志**

```bash
squeue -u "$USER"
sacct -j "$JOB_ID" --format=JobID,State,ExitCode,Elapsed
tail -F "slurm-${JOB_ID}.out" "slurm-${JOB_ID}.err"
```

跑 Search-R1 或 Q-BIT 时，换掉 `# 5. Training` 下的训练命令。用 SSH 转发的话，记得在发起查询的各个节点上[测试检索接口](#从训练机连接检索服务)。

</details>

<details>
<summary><strong>20 条我们的集群训练经验</strong></summary>

| 项目 | 配置 |
| --- | --- |
| 系统环境 | CentOS Linux 7.9.2009，x86_64，Linux 3.10.0-1160.119.1.el7，glibc 2.17 |
| 系统自带 | GCC 4.8.5，Python 2.7.5 |

1、勤用 `source ~/.bashrc`，**装完东西，记得刷新环境。**

2、复制过来的脚本报错，检查**不可见字符**、Windows 换行符和反斜杠后面的空格。可疑的空格直接删掉重敲。

3、NVIDIA 作业里**卡数对不上**，可以用 `unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES` 清掉冲突的 AMD 变量。启动器已经分好卡的话，用 `export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1` 保留原来的分配。

4、**Ray 和 vLLM** 启动时提示线程数或打开文件数超限，用 `ulimit -Hu` 和 `ulimit -Hn` 查看硬上限（这套集群分别为 65535 和 4096）。在各节点启动 Ray 前调高软上限。

```bash
ulimit -Su "$(ulimit -Hu)"
ulimit -Sn "$(ulimit -Hn)"
```

5、**Triton 缓存冲突**，在启动 Ray 前按作业和节点分开建缓存目录。旧缓存报错时，等相关作业结束再把目录移走。

```bash
export TRITON_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/triton_cache_${SLURM_JOB_ID}_${SLURM_NODEID}"
mkdir -p "$TRITON_CACHE_DIR"
```

6、拓扑显示 `NV18`，NCCL 却报 `P2P is disabled between NVLINK connected GPUs`，检查这两张卡的 **GPU P2P 互访**，两个方向都要测。

7、**显存够用尽量在单节点跑。** 这套 A100 集群节点间的 100 Gb/s 换算下来只有 12.5 GB/s，约为高速卡间互联（500–600 GB/s）的 2%。单节点最多 160 GB 总显存，跑 8B 的 PPO 比较勉强。跨节点通讯开销大时，训练速度估计只有平时的 10%。

8、**训练慢**就看日志里的 `timing_s/update_actor` 和 `perf/mfu/actor`。示例里光更新 actor 就用了约 69 秒，MFU 只有 2%–3%，参考范围为 30%–50%。

9、**FSDP** 的卡数尽量取 2 的幂次，注意 mini-batch 能不能被数据并行进程数整除。这套集群上，5 张卡比 4 张慢，7 张卡比 8 张慢了约 20%。

10、通讯延时高时，**rollout 的 TP 能用 1 就用 1**。这套集群上调成 2，耗时反而增加到原来的 2–3 倍。要每卡保留一份完整策略权重，再把 actor 的分片组大小设为 1，更新时同步梯度。

```text
actor_rollout_ref.rollout.tensor_model_parallel_size=1
actor_rollout_ref.actor.fsdp_config.fsdp_size=1
```

11、生成不需要反向传播。检索服务接得住的话，可以**增加生成负载**，把 `actor_rollout_ref.rollout.n` 从 2 或 4 调到 8 或 16。

12、**用梯度累积减少跨节点通讯。** 样本总量不变时，增大 `train_batch_size` 可以少调几次 `update_actor`。单卡放不下就减小 microbatch，累积完再同步梯度。

```text
data.train_batch_size=1024
actor_rollout_ref.actor.ppo_mini_batch_size=64
actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4
```

<details>
<summary><strong>13–20、老系统的环境安装与兼容问题（CentOS 7 / glibc 2.17）</strong></summary>

13、CentOS 7 安装 Miniconda 报 `Installer requires GLIBC >=2.28, but system has 2.17`，可以按发布时间在 [Miniconda 历史版本](https://repo.anaconda.com/miniconda/)里用**二分法**找兼容版本。这样找到的最后一个可用版本是 [Miniconda3-py310_25.3.1-1-Linux-x86_64.sh](https://repo.anaconda.com/miniconda/Miniconda3-py310_25.3.1-1-Linux-x86_64.sh)。

14、**Conda 缓存被占用**，可以把缓存目录设为 `/tmp/$USER/conda_pkgs_temp`。不想被清理就放到自己的 home 下面。

```bash
export CONDA_PKGS_DIRS="$HOME/tmp/conda_pkgs_temp"
mkdir -p "$CONDA_PKGS_DIRS"
```

15、**Conda 一直报 lock**，等安装任务结束后，清掉个人包缓存目录及其 `cache/` 子目录里残留的 `*.lock` 文件，再执行 `conda clean -i`。

16、**`conda-libmamba-solver` 报错**，如果是编译器冲突，可以在 Conda 里装 GCC 和 G++ 12.2，卸载冲突的模块，并去掉 `~/.bashrc` 里自动加载它的那行。

```bash
CONDA_NO_PLUGINS=true CONDA_SOLVER=classic conda install -n base -c conda-forge gcc=12.2.0 gxx=12.2.0
# module unload compiler/gnu/12.2.0
source ~/.bashrc
```

如果还报 `GLIBCXX`，用 `readlink -f "$HOME/miniconda3/lib/libstdc++.so.6"` 看软链接指向。只在个人 Miniconda 里已有兼容的 `libstdc++.so.6.0.34` 时，备份后再改。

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

17、**pip 编译报错**，系统自带的 GCC 4.8.5 可能太老。装包前加载新版 GCC，CUDA 12.1 用 GCC 12.2。

```bash
conda deactivate
module load compiler/gnu/12.2.0
module load compiler/cuda/12.1
conda activate "$CONDA_ENV"
export CC="$(command -v gcc)"
export CXX="$(command -v g++)"
python -m pip install "$PACKAGE"
```

支持 GCC 14.3 的环境可以把下面几行写进启动脚本。

```bash
module load compiler/gnu/14.3.0
export CC="$(command -v gcc)"
export CXX="$(command -v g++)"
```

18、有些包需要 **Rust** 编译，用 [rustup](https://sh.rustup.rs) 安装后执行 `source "$HOME/.cargo/env"` 即可。

19、**pandas 2.3.3 及类似的包**用 pip 安装时容易反复编译失败，请直接用 Conda。

20、这套环境请直接用 **PEFT 0.17.1**，0.18 会报错。Megatron 装不上就用 **FSDP**。

</details>

</details>


## 实验结果

每次检索展示 16 篇文档、最多进行五轮搜索时，Q-BIT 在七个基准中**有六项排名第一**。下表报告端到端精确匹配率（EM，%）。七个基准等权计算，Q-BIT 的宏平均 EM 为 **52.53**。

<div align="center">

| <sub>方法</sub> | <sub>NQ</sub> | <sub>HotpotQA</sub> | <sub>TriviaQA</sub> | <sub>2Wiki</sub> | <sub>MuSiQue</sub> | <sub>Bamboogle</sub> | <sub>PopQA</sub> | <sub>平均值</sub> |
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

## 引用

arXiv 预印本和 BibTeX 引用条目将在此发布，敬请期待！

## 致谢

### 开源项目

感谢 [Search-R1](https://github.com/PeterGriffinJin/Search-R1)、[GiGPO](https://github.com/langfengQ/verl-agent) 和 [IGPO](https://github.com/GuoqingWang1/IGPO) 团队开源各自的实现，为 Q-BIT 的开发提供了帮助。

### AI 辅助

实验始于 2026 年初。当时 AI 工具处理 infra 问题的能力有限，大部分环境搭建和故障排查由团队成员手动完成。我们在不同阶段使用了以下工具。

- **环境兼容与排障**使用了 Cursor（Auto 模式）、ChatGPT（GPT-5.2，免费版）和 DeepSeek（DeepSeek-V3.2）。
- **代码与数据匿名化**由 Codex（GPT-5.5）辅助完成。
- **本次仓库更新与维护**使用了 Codex（GPT-6 Sol/Astra）。

## 许可证

Q-BIT 的原创源代码采用 [Apache License 2.0](LICENSE)。第三方组件保留各自的许可证及署名声明。上游项目的署名信息见 [NOTICE](NOTICE)。

代码许可证不涵盖论文、数据集、检索语料库或模型权重。使用这些资源时，请查阅各自的授权条款。
