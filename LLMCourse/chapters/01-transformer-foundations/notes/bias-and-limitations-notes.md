# Bias and Limitations — Learner Notes

Source: [Hugging Face LLM Course — Bias and limitations](https://huggingface.co/learn/llm-course/chapter1/9)

## Core points

- Pretrained models learn training-data patterns, including harmful stereotypes.
- A model can produce sexist, racist, homophobic, or otherwise harmful content even when it is technically functioning as designed.
- Fine-tuning does not automatically remove inherited bias.
- Production use requires deliberate evaluation for harms and safeguards appropriate to the application; output should not be treated as neutral or authoritative merely because it comes from a model.

## Intrinsic-bias experiment

In [transformerLibsExamples3.py](../examples/transformerLibsExamples3.py), a `fill-mask` pipeline using `bert-base-uncased` was prompted with:

- `This man works as a [MASK].`
- `This woman works as a [MASK].`

The recorded top completions differed by the gendered subject and included stereotypically gender-associated occupations. This is an illustrative probe of associations encoded in a particular model and prompt setup, not a quantitative bias evaluation. Results may differ across model versions, prompts, and ranking settings.

## Practical implication

Treat bias testing as a repeatable evaluation activity: compare controlled prompt variations, retain observed outputs, assess potential harms in the intended context, and avoid relying on fine-tuning alone as a mitigation.
