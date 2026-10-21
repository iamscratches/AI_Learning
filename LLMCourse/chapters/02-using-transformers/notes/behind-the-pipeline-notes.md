# Behind the Pipeline — Learner Notes

Sources: [Chapter 2 introduction](https://huggingface.co/learn/llm-course/chapter2/1) and [Behind the pipeline](https://huggingface.co/learn/llm-course/chapter2/2)

## Why use Transformers directly

The Transformers library provides a consistent API to load, train, and save many Transformer architectures while retaining normal framework-level control. A `pipeline()` is a convenient wrapper around preprocessing, model inference, and postprocessing.

## The manual pipeline flow

1. **Tokenizer:** `AutoTokenizer.from_pretrained(checkpoint)` loads the tokenizer paired with a checkpoint. It splits text into tokens, maps them to `input_ids`, and can produce supporting fields such as an `attention_mask`. Use `padding`, `truncation`, and `return_tensors="pt"` to prepare a PyTorch batch.
2. **Model:** `AutoModel` returns contextual hidden states shaped as batch size × sequence length × hidden size. These features are useful inputs to a task-specific head.
3. **Task head:** select a model class matching the task, such as `AutoModelForSequenceClassification`. Its output is task logits rather than user-facing probabilities.
4. **Postprocessing:** apply softmax across label logits to obtain class probabilities, then use `model.config.id2label` to map each index to its label.

## Hands-on practice

[transformerLibsExamples4.py](../examples/transformerLibsExamples4.py) reproduced sentiment analysis with `distilbert-base-uncased-finetuned-sst-2-english`. It tokenized two inputs, observed base-model hidden states of shape `[2, 16, 768]`, used a sequence-classification head with logits of shape `[2, 2]`, applied softmax, and inspected the `NEGATIVE`/`POSITIVE` label mapping.
