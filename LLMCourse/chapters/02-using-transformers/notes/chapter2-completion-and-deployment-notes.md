# Chapter 2 Completion and Deployment — Learner Notes

Sources: [Basic usage completed](https://huggingface.co/learn/llm-course/chapter2/7) and [Optimized Inference Deployment](https://huggingface.co/learn/llm-course/chapter2/8)

## Chapter 2 basic-usage outcome

The core direct-Transformers workflow is now connected: checkpoint-matched tokenizer and model, text-to-tensor preparation, attention masks and input-length handling, model execution, task heads, and output interpretation.

## Deployment frameworks

- **Text Generation Inference (TGI):** a production Hugging Face server emphasizing predictable deployment, continuous batching, and Flash Attention for efficient GPU serving.
- **vLLM:** a high-throughput server and Python library using PagedAttention to manage KV-cache blocks efficiently; it supports OpenAI-compatible APIs and scalable deployment.
- **llama.cpp:** a lightweight C/C++ runtime for consumer or constrained hardware, using quantized GGUF models and optional GPU acceleration.

All three can expose generation or chat endpoints. Choose based on hardware, throughput needs, operational integration, and portability.

## Generation and resource controls

Temperature, top-p, and top-k shape token selection; repetition, frequency, and presence penalties discourage repeated text; token limits and stop sequences bound output. Production configuration also balances context length, batch size, GPU/CPU memory, and cache management.

## Hands-on practice status

- [transformerLibsExamples9.py](../examples/transformerLibsExamples9.py) configures TGI client usage, but is explicitly marked untested because it targets Linux with NVIDIA CUDA.
- [transformerLibsExamples10.py](../examples/transformerLibsExamples10.py) directly loaded a local quantized SmolLM2 GGUF model with `llama-cpp-python`, used a chat-formatted prompt and generation controls, and retains a recorded output.
- [transformerLibsExamples11.py](../examples/transformerLibsExamples11.py) configures vLLM and sampling parameters, but is explicitly marked untested because it targets Linux with NVIDIA CUDA.
