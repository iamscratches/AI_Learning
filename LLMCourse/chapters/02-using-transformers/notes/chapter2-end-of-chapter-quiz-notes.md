# Chapter 2 End-of-Chapter Quiz — Learner Notes

Source: [Hugging Face LLM Course — End-of-chapter quiz](https://huggingface.co/learn/llm-course/chapter2/9)

## Concepts reinforced

- The language-model workflow is tokenizer preprocessing, model inference, then task-specific output interpretation; a tokenizer may decode model-generated IDs back into text when applicable.
- A base Transformer returns a three-dimensional hidden-state tensor: batch size × sequence length × hidden size.
- A model head is an additional task-specific component that maps base-model representations to outputs such as class logits.
- `AutoModel` selects the architecture corresponding to a checkpoint; it does not train a model automatically.
- WordPiece, BPE, and Unigram are subword tokenization approaches. `tokenizer.tokenize()` returns token strings, while conversion methods map them to IDs.
- Calling the tokenizer object directly is the main API because it can prepare model-ready inputs, including appropriate special tokens and optional tensors.
- Mixed-length batches need padding and attention masking; truncation manages inputs that exceed a model’s length limit.
- Softmax converts classification logits into values that sum to one and can be interpreted as probabilities.
- The tokenizer and model must come from compatible checkpoints. Pairing a BERT tokenizer with a GPT-2 model is incorrect.

## Completion record

Completed the Chapter 2 end-of-chapter quiz. No score was provided.
