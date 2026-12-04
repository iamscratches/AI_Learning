# Chapter 2 — Using Transformers

[Course index](../../README.md) · [Learning roadmap](../../../learning-roadmap.md)

Basic usage and the end-of-chapter quiz are complete. Use this index to revisit the underlying mechanics and the practical status of deployment examples.

| Lesson | Recap | Examples |
| --- | --- | --- |
| 2.1–2.2 Introduction and pipeline internals | [Behind the pipeline](notes/behind-the-pipeline-notes.md) | [4: explicit sentiment pipeline](examples/transformerLibsExamples4.py) |
| 2.3 Models | [Checkpoints and model inputs](notes/models-and-tokenization-notes.md) | [5: save, reload, and Hub calls](examples/transformerLibsExamples5.py), [6: encoding and model inputs](examples/transformerLibsExamples6.py) |
| 2.4 Tokenizers | [Tokenization and IDs](notes/tokenizers-notes.md) | [7: tokenizer lifecycle](examples/transformerLibsExamples7.py) |
| 2.5 Multiple sequences | [Batch shape, padding, and masks](notes/handling-multiple-sequences-notes.md) | [8: batch dimension](examples/transformerLibsExamples8.py) |
| 2.6 Putting it all together | [Model-ready tokenizer calls](notes/putting-it-all-together-notes.md) | [4: tokenizer-to-model flow](examples/transformerLibsExamples4.py), [6: padding and truncation](examples/transformerLibsExamples6.py) |
| 2.7–2.8 Basic usage and deployment | [Completion and deployment trade-offs](notes/chapter2-completion-and-deployment-notes.md) | [9: TGI](examples/transformerLibsExamples9.py), [10: llama.cpp](examples/transformerLibsExamples10.py), [11: vLLM](examples/transformerLibsExamples11.py) |
| 2.9 End-of-chapter quiz | [Revision concepts](notes/chapter2-end-of-chapter-quiz-notes.md) | — |

## Practice status

- Local generation using `llama-cpp-python` in example 10 has recorded output. Its commented server setup remains untested.
- Examples 9 and 11 explicitly remain untested in this environment.
- Examples 5 and 7 contain interactive login and publishing calls; syntax validation does not exercise those calls.
- Dynamic padding of a mixed-length batch, including its attention mask, was subsequently practiced in Chapter 3 example 1. Manually constructing such a batch remains an optional reinforcement exercise.
