# Processing Training Data — Learner Notes

Source: [Hugging Face LLM Course: Chapter 3, section 2 — Processing the data](https://huggingface.co/learn/llm-course/chapter3/2)

## Dataset workflow

- Use `load_dataset()` to obtain a Hub dataset as a `DatasetDict` with named splits. The MRPC configuration of GLUE is a sentence-pair paraphrase-classification dataset with train, validation, and test splits.
- Inspect a split's rows and `features` before training. `ClassLabel` records the integer-to-label mapping, so labels should not be guessed.
- A saved dataset can be reused locally with `load_from_disk()` when it has previously been stored with `save_to_disk()`.

## Tokenizing sentence pairs

Pass the two text columns together to the checkpoint-matched tokenizer. For BERT, the encoded pair includes separator tokens and may include `token_type_ids` to distinguish the first sentence from the second. Other architectures may not use this field, so the tokenizer and model should use the same checkpoint.

## Efficient preprocessing and batching

- Apply a tokenizer function with `Dataset.map(..., batched=True)` to retain the dataset structure and tokenize many examples efficiently. It adds model-input columns such as `input_ids`, `attention_mask`, and, where supported, `token_type_ids`.
- Tokenize with truncation but defer padding. Padding an entire dataset to its longest sequence wastes compute and memory.
- Use `DataCollatorWithPadding(tokenizer=...)` to dynamically pad each batch only to that batch's longest item. Remove raw string columns before creating tensor batches.
- Dynamic padding is usually efficient on general hardware; fixed shapes can be preferable on TPUs.

## Hands-on record

[llmCourseExample1.py](../examples/llmCourseExample1.py) loaded a locally saved GLUE MRPC dataset, inspected its splits, features, metadata, and sample labels, then tokenized the sentence pairs with `bert-base-uncased`. Its recorded outputs show that batched `map()` added `input_ids`, `token_type_ids`, and `attention_mask` to every split. A `DataCollatorWithPadding` batched eight variable-length examples (32–67 tokens) into tensors with shape `[8, 67]`, including an attention mask and labels.

## Connection to the next lesson

The tokenized, dynamically padded batches provide the inputs that the `Trainer` API will use for fine-tuning.
