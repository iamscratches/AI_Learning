# Fine-Tuning with Trainer — Learner Notes

Source: [Hugging Face LLM Course: Fine-tuning a model with the Trainer API](https://huggingface.co/learn/llm-course/chapter3/3)

## Training and evaluation

- `TrainingArguments` configures the output directory, hyperparameters, checkpointing, and evaluation schedule. `Trainer` combines the model, prepared datasets, tokenizer, and data collator; `train()` starts fine-tuning.
- `AutoModelForSequenceClassification` adds a classification head. Newly initialized head weights need training; an initialization warning is expected for a base checkpoint.
- Training loss alone does not measure validation performance. Set `eval_strategy` to `epoch` or `steps`, supply a validation dataset, and provide `compute_metrics` for metrics beyond loss.
- `predict()` returns logits, labels, and metrics. Use `argmax` over class logits, then compare predictions with references using Evaluate's MRPC accuracy and F1 metrics. A fresh model is needed for an independent new run.
- Mixed precision, gradient accumulation, and learning-rate schedules are configurable options; hardware compatibility and effective batch size matter.

## Practice and recorded observations

[llmCourseExample2.py](../examples/llmCourseExample2.py) prepares MRPC sentence pairs, configures a two-label BERT classifier and `Trainer`, and records validation predictions shaped `(408, 2)` and labels shaped `(408,)`. The script also records a three-epoch run: validation accuracy/F1 were 0.8456/0.8877, 0.875/0.9113, and 0.8676/0.9062 respectively. These are recorded observations, not guaranteed reproducible results.

The current file has `metric = evaluate.load(...)` commented out while `compute_metrics` refers to `metric`; therefore the current code needs that metric initialized before its training evaluation can reproduce the recorded metrics. The advanced argument configurations are illustrated after the training call; their training effects are not recorded.

## Next step

Study the full PyTorch training loop to connect Trainer's abstraction to batching, loss, backpropagation, optimizer steps, and evaluation.
