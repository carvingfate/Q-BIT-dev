#!/usr/bin/env bash
#SBATCH --job-name=verl-multi
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#SBATCH --time=30:00:00
# verl 0.5.x, Llama 3.1 8B Instruct, GSM8K.
set -euo pipefail
# Pass ppo (default) or grpo after the script name.
algorithm=${1-ppo}
if (( $# > 1 )) || [[ "$algorithm" != ppo && "$algorithm" != grpo ]]; then
    echo "Usage: sbatch [options] $0 [ppo|grpo]" >&2
    exit 2
fi

# 1. Environment
: "${SLURM_JOB_ID:?Submit this file with sbatch}"
: "${SLURM_JOB_NUM_NODES:?Missing Slurm node count}"
: "${VERL_DIR:?Set VERL_DIR to the shared checkout}"
: "${TRAIN_FILE:?Set TRAIN_FILE to the training parquet file}"
: "${VAL_FILE:?Set VAL_FILE to the validation parquet file}"
: "${MODEL_PATH:?Set MODEL_PATH to the model directory or identifier}"
if [[ -n "${CONDA_ENV:-}" ]]; then
    source "${CONDA_ROOT:-$HOME/miniconda3}/bin/activate" "$CONDA_ENV"
fi
cd "$VERL_DIR"
export PYTHONPATH="$VERL_DIR${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
[[ -r "$TRAIN_FILE" && -r "$VAL_FILE" ]] || { echo 'Check train and validation paths.' >&2; exit 2; }

# 2. Slurm allocation
NNODES="$SLURM_JOB_NUM_NODES"
export GPUS_PER_NODE=2
[[ "$NNODES" == 8 ]] || { echo 'Expected 8 nodes with 2 GPUs each.' >&2; exit 2; }
mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
[[ "${#nodes[@]}" == "$NNODES" ]] || exit 2
head_node="${nodes[0]}"
head_ip="${RAY_HEAD_IP:-$(getent ahostsv4 "$head_node" | awk 'NR==1 {print $1}')}"
: "${head_ip:?Set RAY_HEAD_IP to the reachable compute address}"
export RAY_PORT="${RAY_PORT:-6379}"
export RAY_ADDRESS="$head_ip:$RAY_PORT"
export RAY_HEAD_IP="$head_ip"
ulimit -Sn "$(ulimit -Hn)"
ulimit -Su "$(ulimit -Hu)"

# 3. Start Ray on each node
srun --nodes="$NNODES" --ntasks="$NNODES" --ntasks-per-node=1 \
     --cpus-per-task="$SLURM_CPUS_PER_TASK" --gres="gpu:$GPUS_PER_NODE" \
     --kill-on-bad-exit=1 bash -euc '
    export TRITON_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/triton_cache_${SLURM_JOB_ID}_${SLURM_NODEID}"
    mkdir -p "$TRITON_CACHE_DIR"
    n=$(python3 -c "import torch; print(torch.cuda.device_count())")
    [[ "$n" == "$GPUS_PER_NODE" ]] || { echo "Check GPU allocation and visibility." >&2; exit 2; }
    if [[ "$SLURM_NODEID" == 0 ]]; then
        exec ray start --head --node-ip-address="$RAY_HEAD_IP" --port="$RAY_PORT" \
            --num-cpus="$SLURM_CPUS_PER_TASK" --num-gpus="$n" \
            --include-dashboard=false --block
    fi
    for attempt in {1..60}; do
        if ray status --address="$RAY_ADDRESS" >/dev/null 2>&1; then
            exec ray start --address="$RAY_ADDRESS" --num-cpus="$SLURM_CPUS_PER_TASK" \
                --num-gpus="$n" --block
        fi
        sleep 2
    done
    echo "Timed out waiting for Ray head." >&2
    exit 1
' &
ray_step=$!
trap 'kill -TERM "$ray_step" 2>/dev/null || true; wait "$ray_step" 2>/dev/null || true' EXIT

# 4. Wait for all 16 GPUs
for attempt in {1..90}; do
    kill -0 "$ray_step" 2>/dev/null || { echo 'Ray step exited.' >&2; exit 1; }
    if ray status --address="$RAY_ADDRESS" >/dev/null 2>&1; then break; fi
    if (( attempt == 90 )); then
        echo 'Timed out waiting for Ray status.' >&2
        exit 1
    fi
    sleep 2
done
python3 - <<'PY'
import os
import time
import ray

ray.init(address=os.environ["RAY_ADDRESS"])
expected = int(os.environ["SLURM_JOB_NUM_NODES"])
gpus = int(os.environ["GPUS_PER_NODE"])
for _ in range(90):
    live = [node["Resources"].get("GPU", 0) for node in ray.nodes() if node["Alive"]]
    if len(live) == expected and all(n == gpus for n in live):
        break
    time.sleep(2)
else:
    raise SystemExit("Ray GPU counts do not match the Slurm allocation")
ray.shutdown()
PY
ray status --address="$RAY_ADDRESS"

# 5. Training
if [[ "$algorithm" == ppo ]]; then
    algo_args=(
        algorithm.adv_estimator=gae
        actor_rollout_ref.actor.ppo_mini_batch_size=64
        actor_rollout_ref.actor.use_kl_loss=False
        actor_rollout_ref.rollout.n=1
        critic.optim.lr=1e-5
        critic.model.path="$MODEL_PATH"
        critic.ppo_micro_batch_size_per_gpu=4
        trainer.logger=console
        trainer.val_before_train=False
        trainer.save_freq=10
        trainer.test_freq=10
    )
else
    algo_args=(
        algorithm.adv_estimator=grpo
        data.filter_overlong_prompts=True
        actor_rollout_ref.model.use_remove_padding=True
        actor_rollout_ref.actor.ppo_mini_batch_size=128
        actor_rollout_ref.actor.use_kl_loss=True
        actor_rollout_ref.actor.kl_loss_coef=0.001
        actor_rollout_ref.actor.kl_loss_type=low_var_kl
        actor_rollout_ref.actor.entropy_coeff=0
        actor_rollout_ref.actor.strategy=fsdp2
        actor_rollout_ref.model.enable_gradient_checkpointing=False
        actor_rollout_ref.actor.fsdp_config.param_offload=True
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
        actor_rollout_ref.rollout.name=vllm
        actor_rollout_ref.rollout.n=2
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4
        actor_rollout_ref.ref.fsdp_config.param_offload=False
        actor_rollout_ref.ref.strategy=fsdp2
        trainer.critic_warmup=0
        trainer.logger='[console,tensorboard]'
        trainer.project_name=verl_examples
        trainer.experiment_name="$SLURM_JOB_NAME-$SLURM_JOB_ID"
        trainer.save_freq=20
        trainer.test_freq=5
    )
fi

if [[ "$NNODES" == 1 ]]; then
    algo_args+=(ray_init.num_cpus="$SLURM_CPUS_PER_TASK")
fi

python3 -m verl.trainer.main_ppo \
    data.train_files="$TRAIN_FILE" \
    data.val_files="$VAL_FILE" \
    data.train_batch_size=1024 \
    data.max_prompt_length=1024 \
    data.max_response_length=1024 \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
    algorithm.use_kl_in_reward=False \
    trainer.n_gpus_per_node="$GPUS_PER_NODE" \
    trainer.nnodes="$NNODES" \
    trainer.total_epochs=15 \
    "${algo_args[@]}" 2>&1 | tee "train-${SLURM_JOB_ID}.log"
