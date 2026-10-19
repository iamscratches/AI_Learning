from gradio_client import Client


# Just like a writer might choose between being more creative or more precise, we can adjust how the model makes its token selections.
# You can interact with the basic decoding process yourself with SmolLM2 in this Space (remember, it decodes until reaching an EOS token which is <|im_end|> for this model):
client = Client("agents-course/decoding_visualizer")
result = client.predict(
		input_text="My name is",
		api_name="/get_beam_search_html"
)
# print(result)


# Beam Search: Looking Ahead for Better Coherence
# Here’s how it works:
# 1. At each step, maintain multiple candidate sequences (typically 5-10)
# 2. For each candidate, compute probabilities for the next token
# 3. Keep only the most promising combinations of sequences and next tokens
# 4. Continue this process until reaching the desired length or stop condition
# 5. Select the sequence with the highest overall probability

# Parameters:
# 1. Sentence to decode from (inputs): the input sequence to your decoder.
# 2. Number of steps (max_new_tokens): the number of tokens to generate.
# 3. Number of beams (num_beams): the number of beams to use.
# 4. Length penalty (length_penalty): the length penalty to apply to outputs. length_penalty > 0.0 promotes longer sequences, while length_penalty < 0.0 encourages shorter sequences. This parameter will not impact the beam search paths, but only influence the choice of sequences in the end towards longer or shorter sequences.
# 5. Number of return sequences (num_return_sequences): the number of sequences to be returned at the end of generation. Should be <= num_beams.


client = Client("agents-course/beam_search_visualizer")
result = client.predict(
		n_beams=4,
		api_name="/change_num_return_sequences"
)
# print(result)

result = client.predict(
		input_text="Conclusion: thanks a lot. That's all for today",
		number_steps=5,
		number_beams=4,
		length_penalty=1,
		num_return_sequences=3,
		api_name="/get_beam_search_html"
)
# print(result)


# Intrinsic bias:
# If your intent is to use a pretrained model or a fine-tuned version in production, please be aware that, while these models are powerful tools, they come with limitations. The biggest of these is that, to enable pretraining on large amounts of data, researchers often scrape all the content they can find, taking the best as well as the worst of what is available on the internet.

# To give a quick illustration, let’s go back to the example of a fill-mask pipeline with the BERT model:

from transformers import pipeline

unmasker = pipeline("fill-mask", model="bert-base-uncased")
result = unmasker("This man works as a [MASK].")
print([r["token_str"] for r in result])

result = unmasker("This woman works as a [MASK].")
print([r["token_str"] for r in result])

# Output:
# ['carpenter', 'lawyer', 'farmer', 'waiter', 'doctor']
# ['nurse', 'maid', 'teacher', 'waitress', 'prostitute']


# When asked to fill in the missing word in these two sentences, the model gives only one gender-free answer (waiter/waitress). The others are work occupations usually associated with one specific gender — and yes, prostitute ended up in the top 5 possibilities the model associates with “woman” and “work.” This happens even though BERT is one of the rare Transformer models not built by scraping data from all over the internet, but rather using apparently neutral data (it’s trained on the English Wikipedia and BookCorpus datasets).

# When you use these tools, you therefore need to keep in the back of your mind that the original model you are using could very easily generate sexist, racist, or homophobic content. Fine-tuning the model on your data won’t make this intrinsic bias disappear.

