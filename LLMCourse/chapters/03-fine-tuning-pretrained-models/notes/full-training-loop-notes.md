# A Full Training Loop — Learner Notes

Source: [Hugging Face LLM Course: A full training loop](https://huggingface.co/learn/llm-course/chapter3/4)

## Prepare and train

- Remove raw text and index columns, rename `label` to `labels`, and format the dataset as PyTorch tensors. Use `DataLoader` and a padding collator to make batches; shuffle training data.
- A sequence-classification model returns loss when given labels and logits for each class. AdamW updates model parameters; a scheduler changes the learning rate across training steps.
- Put the model and batches on the same device. In training mode, each batch follows: forward pass → loss → backward pass → optimizer step → scheduler step → clear gradients.
- For evaluation, use `model.eval()` to change layer behavior and `torch.no_grad()` to disable gradient tracking. Convert logits to class predictions and accumulate batches for accuracy and F1.
- Accelerate wraps the model, optimizer, and dataloaders with `accelerator.prepare()` and replaces `loss.backward()` with `accelerator.backward(loss)` to support different device and distributed setups. Gradient clipping, accumulation, mixed precision, and checkpoints are further options.

## Practice

[llmCourseExample3.py](../examples/llmCourseExample3.py) prepares the MRPC data and records a batch shape of `[8, 78]`, model logits of `[8, 2]`, 1,377 planned training steps, and CPU device selection. Its manual training, evaluation, and Accelerate loops are currently commented out; no loop evaluation metrics are recorded there.

[train.py](../examples/train.py) implements the Accelerate training loop, gathers validation predictions with `gather_for_metrics`, calculates MRPC metrics, and saves the unwrapped model and tokenizer. The user reported experimenting with the examples; the file itself does not record a training outcome, evaluation score, or distributed-run result. Its saved-model output path is relative to the working directory.
