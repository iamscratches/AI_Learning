# Using Pretrained Models — Learner Notes

Source: [Hugging Face LLM Course: Using pretrained models](https://huggingface.co/learn/llm-course/chapter4/2)

- Select a checkpoint suitable for the task and language; the Hub's task filters help find candidates. A model head trained for masked language modeling is not automatically a meaningful text classifier.
- A Hub model identifier can be passed to `pipeline()` for convenient inference. Alternatively, load the matching tokenizer and task-specific model directly with `from_pretrained()`.
- Architecture-specific classes work for their architecture; `AutoTokenizer` and task-specific `AutoModel` classes make switching compatible checkpoints easier.
- Review the model card for training data, intended uses, limitations, and biases before relying on predictions.

## Practice

[llmCourseExample1.py](../examples/llmCourseExample1.py) uses French `camembert-base` in a fill-mask pipeline and records candidates including `chat`, `canapé`, `bureau`, `site`, and `balcon`. The highest-scoring candidate in that example is not necessarily the most sensible answer.

The example also records predictions from `CobuildX-AI/InDIM-small` for two masks in a romanized Bengali prompt: each mask has a separate candidate list, and the other mask remains in each recorded sequence. It compares architecture-specific CamemBERT loading with `AutoTokenizer` and `AutoModelForMaskedLM`. `trust_remote_code=True` permits execution of repository-provided code, so inspect and trust that code before using it.
