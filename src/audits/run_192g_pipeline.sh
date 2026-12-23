#!/usr/bin/env bash
set -u
cd /mnt/workspace || exit 1
export PYTHONUNBUFFERED=1

echo "=== [192GB AMD ROCm PIPELINE START] $(date) ==="
python3 -c "import torch; print('GPU:', torch.cuda.get_device_name(0), 'VRAM_GB:', round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1), 'HIP:', getattr(torch.version,'hip',None))"
df -h /mnt/workspace /tmp /dev/shm 2>/dev/null || df -h /mnt/workspace

echo "=== [WAVE 0] Uncontended Real 192GB AMD ROCm Hardware Phase Audit ==="
python3 exp_192g_parallel_frontier.py --mode rocm_hw 2>&1 | tee /mnt/workspace/log_rocm_hw.txt

echo "=== [WAVE 1] 3-Way Parallel Cross-Family Native bf16 (Llama-3.1-8B + Mistral-7B-v0.3 + Gemma-2-9B) ==="
python3 exp_192g_parallel_frontier.py --mode model --model_id LLM-Research/Meta-Llama-3.1-8B --family Meta-Llama-3.1 --params_b 8.0 --tag llama31_8b --seed_base 1100 > /mnt/workspace/log_llama31_8b.txt 2>&1 &
PID1=$!
python3 exp_192g_parallel_frontier.py --mode model --model_id LLM-Research/Mistral-7B-v0.3 --family Mistral-v0.3 --params_b 7.2 --tag mistral_7b --seed_base 1200 > /mnt/workspace/log_mistral_7b.txt 2>&1 &
PID2=$!
python3 exp_192g_parallel_frontier.py --mode model --model_id LLM-Research/gemma-2-9b --family Google-Gemma-2 --params_b 9.2 --tag gemma2_9b --seed_base 1300 > /mnt/workspace/log_gemma2_9b.txt 2>&1 &
PID3=$!
wait $PID1 $PID2 $PID3
echo "=== [WAVE 1 DONE] $(date) ==="
tail -n 3 /mnt/workspace/log_llama31_8b.txt /mnt/workspace/log_mistral_7b.txt /mnt/workspace/log_gemma2_9b.txt

echo "=== [WAVE 2] Cross-Architecture Sparse MoE Native bf16 (Qwen3-30B-A3B, 30.5B) ==="
python3 exp_192g_parallel_frontier.py --mode model --model_id Qwen/Qwen3-30B-A3B --family Qwen3-MoE --params_b 30.5 --tag qwen3_30b_moe --seed_base 1400 2>&1 | tee /mnt/workspace/log_qwen3_30b_moe.txt
echo "=== [WAVE 2 DONE] $(date) ==="

echo "=== [WAVE 3] Single-Card 192GB Native bf16 Flagship (Qwen2.5-72B, 72.7B, ~146GB VRAM!) ==="
df -h /mnt/workspace
python3 exp_192g_parallel_frontier.py --mode model --model_id Qwen/Qwen2.5-72B --family Qwen2.5-72B-Dense --params_b 72.7 --tag qwen25_72b --seed_base 1500 2>&1 | tee /mnt/workspace/log_qwen25_72b.txt
echo "=== [WAVE 3 DONE] $(date) ==="

echo "=== [MERGE] Combining all 192GB results ==="
python3 exp_192g_parallel_frontier.py --mode merge
echo "=== [ALL 192GB WAVES COMPLETE] $(date) ==="
