# Putting It All Together — Learner Notes

Source: [Hugging Face LLM Course — Putting it all together](https://huggingface.co/learn/llm-course/chapter2/6)

## Preferred model-input workflow

After understanding the individual tokenization steps, call the checkpoint-matched tokenizer directly. It returns the fields the model requires, such as `input_ids` and an `attention_mask`, and includes any additional model-specific fields when needed.

The same tokenizer API accepts either one sequence or a list of sequences. It can:

- pad to the longest sequence, model maximum, or a specified length;
- truncate to the model maximum or a chosen `max_length`;
- return inputs as framework tensors, for example PyTorch with `return_tensors="pt"` or NumPy with `return_tensors="np"`.

## Special tokens and model compatibility

Direct tokenizer calls add the special tokens expected by the model’s pretraining. Manually tokenizing then converting tokens to IDs does not add them automatically. Use the matching tokenizer rather than recreating its rules, vocabulary, or special-token behavior by hand.

## Complete pattern

```python
tokens = tokenizer(sequences, padding=True, truncation=True, return_tensors="pt")
output = model(**tokens)
```

This safely packages a variable-length batch and passes every produced input field to the model. It is the practical replacement for manually constructing IDs, padding, and attention masks in ordinary use.
