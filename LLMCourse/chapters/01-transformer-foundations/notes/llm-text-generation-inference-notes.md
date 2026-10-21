# LLM Text Generation Inference — Learner Notes

Source: [Hugging Face LLM Course — Deep dive into Text Generation Inference with LLMs](https://huggingface.co/learn/llm-course/chapter1/8)

## Inference flow

Inference generates text one next token at a time from the prompt and generated tokens. Attention weights relevant context, while context length limits usable tokens.

- **Prefill** tokenizes, embeds, and processes the prompt; it affects time to first token.
- **Decode** selects each next token; it affects time per output token.

## Generation controls

- Temperature, top-k, and top-p control sampling variation and candidates.
- Presence/frequency penalties discourage repetition; token limits, stop sequences, and EOS bound response length.
- Beam search compares multiple continuations and selects the highest-scoring result; it uses more compute.

## Performance trade-offs

Track time to first token, time per output token, throughput, and VRAM. Longer context costs more; KV caching trades added memory for faster decoding.

## Hands-on practice

In [transformerLibsExamples3.py](../examples/transformerLibsExamples3.py), `gradio_client.Client` was used with the SmolLM2 decoding visualizer and the beam-search visualizer. The beam-search run configured a prompt, five generated steps, four beams, length penalty `1`, and three returned sequences. No specific output result was recorded.
