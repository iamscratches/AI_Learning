from pathlib import Path
from transformers.utils import logging
logging.set_verbosity_error()
logging.disable_progress_bar()

# # llama.cpp:
# # llama.cpp is a highly optimized C/C++ implementation originally designed for running LLaMA models on consumer hardware. It focuses on CPU efficiency with optional GPU acceleration and is ideal for resource-constrained environments. llama.cpp uses quantization techniques to reduce model size and memory requirements while maintaining good performance. It implements optimized kernels for various CPU architectures and supports basic KV cache management for efficient token generation.

# # Quantization in llama.cpp reduces the precision of model weights from 32-bit or 16-bit floating point to lower precision formats like 8-bit integers (INT8), 4-bit, or even lower. This significantly reduces memory usage and improves inference speed with minimal quality loss.
# # Key quantization features in llama.cpp include:
# #     1. Multiple Quantization Levels: Supports 8-bit, 4-bit, 3-bit, and even 2-bit quantization
# #     2. GGML/GGUF Format: Uses custom tensor formats optimized for quantized inference
# #     3. Mixed Precision: Can apply different quantization levels to different parts of the model
# #     4. Hardware-Specific Optimizations: Includes optimized code paths for various CPU architectures (AVX2, AVX-512, NEON)
# # This approach enables running billion-parameter models on consumer hardware with limited memory, making it perfect for local deployments and edge devices.

# # llama.cpp prioritizes simplicity and portability. Its server implementation is lightweight and can run on a wide range of hardware, from powerful servers to consumer laptops and even some high-end mobile devices. With minimal dependencies and a simple C/C++ core, it’s easy to deploy in environments where installing Python frameworks would be challenging. The server provides an OpenAI-compatible API while maintaining a much smaller resource footprint than other solutions.

# # ===========================================================================================

# # INSTALLATION AND BASIC SETUP

# # # Clone the repository
# # git clone https://github.com/ggml-org/llama.cpp.git
# # cd llama.cpp

# # # Build the project
# # make

# # # Download the SmolLM2-1.7B-Instruct-GGUF model
# # curl -L -O https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF/resolve/main/smollm2-1.7b-instruct.Q4_K_M.gguf

# # # Start the server
# # ./server \
# #     -m smollm2-1.7b-instruct.Q4_K_M.gguf \
# #     --host 0.0.0.0 \
# #     --port 8080 \
# #     -c 4096 \
# #     --n-gpu-layers 0  # Set to a higher number to use GPU

# from huggingface_hub import InferenceClient

# # Initialize client pointing to llama.cpp server
# client = InferenceClient(
#     model="http://localhost:8080/v1",  # URL to the llama.cpp server
#     token="sk-no-key-required",  # llama.cpp server requires this placeholder
# )

# # Text generation
# response = client.text_generation(
#     "Tell me a story",
#     max_new_tokens=100,
#     temperature=0.7,
#     top_p=0.95,
#     details=True,
# )
# print(response.generated_text)

# # For chat format
# response = client.chat_completion(
#     messages=[
#         {"role": "system", "content": "You are a helpful assistant."},
#         {"role": "user", "content": "Tell me a story"},
#     ],
#     max_tokens=100,
#     temperature=0.7,
#     top_p=0.95,
# )
# print(response.choices[0].message.content)

# # Alternatively, you can use the OpenAI client:
# from openai import OpenAI

# # Initialize client pointing to llama.cpp server
# client = OpenAI(
#     base_url="http://localhost:8080/v1",
#     api_key="sk-no-key-required",  # llama.cpp server requires this placeholder
# )

# # Chat completion
# response = client.chat.completions.create(
#     model="smollm2-1.7b-instruct",  # Model identifier can be anything as server only loads one model
#     messages=[
#         {"role": "system", "content": "You are a helpful assistant."},
#         {"role": "user", "content": "Tell me a story"},
#     ],
#     max_tokens=100,
#     temperature=0.7,
#     top_p=0.95,
# )
# print(response.choices[0].message.content)

# # NOTE: This part of python file is untested as it required multiple configuration and cmake installation



# Using llama-cpp-python package for direct model access
#       run `python -m pip install llama-cpp-python` for installing llama_cpp
# Download the local compatible GGUF model:
        # mkdir -p models
        # hf download bartowski/SmolLM2-1.7B-Instruct-GGUF \
        # SmolLM2-1.7B-Instruct-Q4_K_M.gguf \
        # --local-dir models


from llama_cpp import Llama

# Load the model
llm = Llama(
    model_path=str(Path(__file__).resolve().parents[3] / "modelCheckpoints" / "models" / "SmolLM2-1.7B-Instruct-Q4_K_M.gguf"),
    verbose=False,
    n_ctx=4096,  # Context window size
    n_threads=8,  # CPU threads
    n_gpu_layers=0,  # GPU layers (0 = CPU only)
)

# Format prompt according to the model's expected format
prompt = """<|im_start|>system
You are a creative storyteller.
<|im_end|>
<|im_start|>user
Write a creative story
<|im_end|>
<|im_start|>assistant
"""

# Generate response with precise parameter control
output = llm(
    prompt,
    max_tokens=200,
    temperature=0.8,
    top_p=0.95,
    frequency_penalty=0.5,
    presence_penalty=0.5,
    stop=["<|im_end|>"],
)

# print(output["choices"][0]["text"])
# Output:
# In a small, secluded village nestled between two great mountains, there lived a young girl named Luna. She was known for her extraordinary gift – the ability to see into the realms of dreams. With just a glance, Luna could sense the deepest desires and darkest fears of those around her.

# One day, a mysterious traveler arrived in the village, his eyes shrouded in shadows and his voice low and mysterious. He sought out Luna, drawn by an unseen force that seemed to beckon him towards the young dreamer. The traveler's eyes locked onto Luna's as he approached, and she felt the stirrings of a dream stirringwithin her.

# "Follow me," he whispered, disappearing into the mist-shrouded mountains. Luna hesitated for a moment before following, her heart pounding with excitement and apprehension. As they climbed higher into the mountains, the air grew thinner and the sky turned a deep shade of indigo. Luna's sense of sight began to blur, and she felt
