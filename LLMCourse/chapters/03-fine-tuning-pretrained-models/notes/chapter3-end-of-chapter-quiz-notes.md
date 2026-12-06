# Chapter 3 End-of-Chapter Quiz — Revision Notes

Source: [Hugging Face LLM Course: End-of-chapter quiz](https://huggingface.co/learn/llm-course/chapter3/7)

The quiz covers supervised fine-tuning fundamentals. Its questions require sign-in and were not accessible for review; the points below are chapter revision, not a transcript or a claim about specific quiz questions.

- Prepare labeled data with a checkpoint-matched tokenizer, batched dataset mapping, and dynamic padding for each batch.
- `Trainer` combines a task-specific model, training arguments, datasets, a collator, and evaluation metrics. Validation accuracy and F1 help assess predictions beyond training loss.
- A manual PyTorch loop performs a forward pass, backpropagation, optimizer and scheduler steps, and gradient clearing. Evaluation uses `model.eval()` and `torch.no_grad()`.
- Accelerate helps prepare training components for different devices and distributed execution. Learning curves can reveal possible overfitting, underfitting, or instability.

See the [chapter recap](fine-tuning-chapter-summary-notes.md) for links to the detailed notes. Quiz completion was reported; no score or certificate outcome was provided.
