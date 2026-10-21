# Handling Multiple Sequences — Learner Notes

Source: [Hugging Face LLM Course — Handling multiple sequences](https://huggingface.co/learn/llm-course/chapter2/5)

## Batches and tensor shape

Transformers expect a batch dimension, even for one sequence. A one-dimensional `input_ids` tensor therefore fails, while wrapping the IDs in an outer list produces a valid batch of size one. Batching sends multiple sequences through the model together and requires rectangular tensors.

## Padding and attention masks

Sequences in a batch often have different lengths. Padding inserts the tokenizer’s padding ID to make them equal length, but padding is not meaningful input and must be ignored by attention. An attention mask has the same shape as `input_ids`: `1` marks real tokens to attend to and `0` marks padding to ignore. Without this mask, padded batch results can differ from processing the same shorter sequence alone.

## Sequence-length limits

Every model has a maximum supported input length. For longer text, use a model designed for a larger context window or truncate the input, accepting that truncation discards content.

## Hands-on practice

[transformerLibsExamples8.py](../examples/transformerLibsExamples8.py) manually tokenized a sentiment input with the DistilBERT checkpoint, observed that a one-dimensional tensor fails, added the outer batch dimension, and obtained classification logits. The script records padding, masks, and length limits as learning notes; it does not yet manually run a padded mixed-length batch with an attention mask.
