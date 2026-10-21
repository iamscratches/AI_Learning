# Chapter 1 Foundations Quiz — Learner Notes

Source: [Hugging Face LLM Course — Ungraded quiz](https://huggingface.co/learn/llm-course/chapter1/7)

## Concepts reinforced

- Model Hub checkpoints are associated with particular task capabilities; select a checkpoint and pipeline that match the intended task.
- A named-entity-recognition pipeline identifies entity spans such as people, organizations, and locations. Grouping combines related token-level predictions into entities.
- A fill-mask pipeline requires the model’s expected mask token. For `bert-base-cased`, that token is `[MASK]`.
- Zero-shot classification needs candidate labels; without them, it has no target categories to rank.
- Transfer learning reuses learned weights from a pretrained model as the starting point for a downstream model or task.
- Language-model pretraining is commonly self-supervised, so it does not require manually labelled examples in the usual supervised-learning sense.
- Architecture defines the operations and layer structure; weights are the learned parameter values. “Model” is broader and can refer to either depending on context.
- Architecture should fit the task: decoder models for prompt completion, encoder-decoder models for summarization, and encoder models for input classification.
- Bias can enter through pretrained models, training data, or the optimization objective.

## Revision use

Use these checks to decide whether a pipeline call has the correct task name, required input shape, model family, and expected output type before treating its result as meaningful.
