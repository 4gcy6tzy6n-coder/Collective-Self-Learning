#!/usr/bin/env bash
set -u
cd /mnt/workspace || exit 1
export PYTHONUNBUFFERED=1

echo "=== [192GB AMD ROCm PIPELINE v2 - PARALLEL COMPUTE + PREFETCH] $(date) ==="
if [ ! -f /mnt/workspace/exp_192g_rocm_hardware.json ]; then
  python3 exp_192g_parallel_frontier.py --mode rocm_hw 2>&1 | tee /mnt/workspace/log_rocm_hw.txt
else
  echo "[WAVE 0] Reusing existing exp_192g_rocm_hardware.json"
fi

echo "=== [PREFETCH] Background-downloading Qwen/Qwen2.5-72B while Wave 1+2 run! ==="
python3 -c "from modelscope import snapshot_download; print('[PREFETCH 72B] Done:', snapshot_download('Qwen/Qwen2.5-72B', cache_dir='/mnt/workspace/ms_cache_qwen25_72b'), flush=True)" > /mnt/workspace/log_prefetch_72b.txt 2>&1 &
PID_72B_DL=$!

echo "=== [WAVE 1+2 4-WAY PARALLEL] Llama-3.1-8B + Mistral-7B-v0.3 + Gemma-2-9B + Qwen3-30B-A3B (114GB/192GB VRAM) ==="
python3 exp_192g_parallel_frontier.py --mode model --model_id LLM-Research/Meta-Llama-3.1-8B --family Meta-Llama-3.1 --params_b 8.0 --tag llama31_8b --seed_base 1100 > /mnt/workspace/log_llama31_8b.txt 2>&1 &
P1=$!
python3 exp_192g_parallel_frontier.py --mode model --model_id LLM-Research/Mistral-7B-v0.3 --family Mistral-v0.3 --params_b 7.2 --tag mistral_7b --seed_base 1200 > /mnt/workspace/log_mistral_7b.txt 2>&1 &
P2=$!
python3 exp_192g_parallel_frontier.py --mode model --model_id LLM-Research/gemma-2-9b --family Google-Gemma-2 --params_b 9.2 --tag gemma2_9b --seed_base 1300 > /mnt/workspace/log_gemma2_9b.txt 2>&1 &
P3=$!
python3 exp_192g_parallel_frontier.py --mode model --model_id Qwen/Qwen3-30B-A3B --family Qwen3-MoE --params_b 30.5 --tag qwen3_30b_moe --seed_base 1400 > /mnt/workspace/log_qwen3_30b_moe.txt 2>&1 &
P4=$!

wait $P1 $P2 $P3 $P4
echo "=== [WAVE 1+2 DONE] $(date) ==="
tail -n 2 /mnt/workspace/log_llama31_8b.txt /mnt/workspace/log_mistral_7b.txt /mnt/workspace/log_gemma2_9b.txt /mnt/workspace/log_qwen3_30b_moe.txt

echo "=== [WAIT PREFETCH 72B] Ensuring Qwen2.5-72B weights are ready on disk ==="
wait $PID_72B_DL
tail -n 2 /mnt/workspace/log_prefetch_72b.txt

echo "=== [WAVE 3] Single-Card 192GB Native bf16 Flagship (Qwen2.5-72B, 72.7B, ~146GB VRAM!) ==="
python3 exp_192g_parallel_frontier.py --mode model --model_id Qwen/Qwen2.5-72B --family Qwen2.5-72B-Dense --params_b 72.7 --tag qwen25_72b --seed_base 1500 2>&1 | tee /mnt/workspace/log_qwen25_72b.txt
echo "=== [WAVE 3 DONE] $(date) ==="

echo "=== [MERGE] Combining all 192GB results ==="
python3 exp_192g_parallel_frontier.py --mode merge
echo "=== [ALL 192GB WAVES COMPLETE] $(date) ==="
