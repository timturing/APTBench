export CUDA_VISIBLE_DEVICES=4,5,6,7
nohup vllm serve /home/user/Qwen/Qwen3-0.6B \
    --served-model-name Qwen3-0.6B \
    --tensor-parallel-size 4 \
    --port 8001 > logs/serve.log 2>&1 &