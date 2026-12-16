#!/usr/bin/env bash
#SBATCH --job-name=verl-single
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=48
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#SBATCH --time=24:00:00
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

# 2. Slurm allocation (4 GPUs by default, or sbatch --gres=gpu:2)
NNODES="$SLURM_JOB_NUM_NODES"
[[ "$NNODES" == 1 ]] || { echo 'Expected a single node.' >&2; exit 2; }
: "${SLURM_CPUS_PER_TASK:?Missing Slurm CPU allocation}"
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
visible=$(python3 -c 'import torch; print(torch.cuda.device_count())')
GPUS_PER_NODE="${SLURM_GPUS_ON_NODE:-$visible}"
if [[ "$visible" != "$GPUS_PER_NODE" || ! "$visible" =~ ^(2|4)$ ]]; then
    echo "Expected 2 or 4 GPUs. Slurm allocated $GPUS_PER_NODE, PyTorch sees $visible." >&2
    exit 2
fi

# 3. Job-local Triton cache and process limits
export TRITON_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/triton_cache_${SLURM_JOB_ID}"
mkdir -p "$TRITON_CACHE_DIR"
ulimit -Sn "$(ulimit -Hn)"
ulimit -Su "$(ulimit -Hu)"

# 4. Let verl initialize Ray on this node.
export RAY_ADDRESS=local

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
