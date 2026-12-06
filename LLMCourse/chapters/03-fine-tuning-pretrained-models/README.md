# Chapter 3 — Fine-Tuning a Pretrained Model

[Course index](../../README.md) · [Learning roadmap](../../../learning-roadmap.md)

The introduction, data-processing, Trainer, and full training loop lessons are complete. This chapter moves from using pretrained checkpoints to adapting one for a specific task.

| Lesson | Recap | Examples |
| --- | --- | --- |
| 3.1 Introduction | [Fine-tuning chapter overview](notes/fine-tuning-introduction-notes.md) | — |
| 3.2 Processing the data | [Datasets, tokenization, and dynamic padding](notes/processing-training-data-notes.md) | [1: MRPC loading and dynamic padding](examples/llmCourseExample1.py) |
| 3.3 Fine-tuning with Trainer | [Trainer and evaluation](notes/trainer-fine-tuning-notes.md) | [2: BERT training and metrics](examples/llmCourseExample2.py) |
| 3.4 A full training loop | [Training and evaluation loops](notes/full-training-loop-notes.md) | [3: manual loop](examples/llmCourseExample3.py), [Accelerate training](examples/train.py), [CUDA-required training](examples/train2.py) |
| 3.5 Understanding learning curves | [Loss, accuracy, and training patterns](notes/learning-curves-notes.md) | [4: TensorBoard and early stopping](examples/llmCourseExample4.py) |
| 3.6 Fine-tuning, Check! | [Chapter recap](notes/fine-tuning-chapter-summary-notes.md) | — |
| 3.7 End-of-chapter quiz | [Revision notes](notes/chapter3-end-of-chapter-quiz-notes.md) | — |

## Learning position

- Chapter 3, sections 1–6 have been read.
- Dataset preparation was practiced in example 1; example 2 records a three-epoch training run and validation metrics. Its current metric initialization is commented out; see the notes.
- Experimented with manual and Accelerate training examples; no evaluation metrics are recorded in these files.
- Experimented with learning-curve logging and early-stopping configuration in example 4; its current callback import is missing and no curve results are recorded.
- The end-of-chapter quiz is complete; no score or certificate outcome was reported.
- The next course chapter covers sharing models and tokenizers.
