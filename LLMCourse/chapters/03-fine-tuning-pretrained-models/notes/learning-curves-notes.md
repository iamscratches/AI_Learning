# Understanding Learning Curves — Learner Notes

Source: [Hugging Face LLM Course: Understanding Learning Curves](https://huggingface.co/learn/llm-course/chapter3/5)

## Reading the curves

- Plot training and validation loss and task metrics against steps or epochs. Loss often falls as learning progresses; accuracy can plateau because predictions must cross a decision boundary before it changes.
- A widening gap, particularly falling training loss with rising validation loss, suggests overfitting. Consider early stopping, regularization, or more varied data.
- Poor training and validation performance can indicate underfitting; check preprocessing, learning rate, training duration, and model capacity.
- Highly erratic curves can reflect an unsuitable learning rate, noisy batches, or data issues. Investigate and test changes such as lowering the learning rate, increasing batch size, or clipping gradients.
- A plateau alone does not establish that a model generalizes well: inspect validation metrics and use appropriate held-out evaluation.

## Practice

[llmCourseExample4.py](../examples/llmCourseExample4.py) configures BERT MRPC fine-tuning with evaluation every 50 steps, logging every 10 steps, local TensorBoard reporting, and an early-stopping callback with patience 3. It includes a command for viewing the logs locally. The user reported experimenting with the code; the file records no curve, metric, or early-stopping outcome.

The current file references `EarlyStoppingCallback` without importing it, so it needs that import before it can run as written. Its evaluation and checkpoint intervals differ (50 and 100 steps); checkpoint timing should be considered when interpreting early stopping and best-model selection. The course's illustrative erratic-curve code increases the stated learning rate despite its prose recommending a decrease; check the actual values when experimenting.
