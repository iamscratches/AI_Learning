from transformers.utils import logging
logging.set_verbosity_error()
logging.disable_progress_bar()

# 1. Tokenizers
# They serve one purpose: to translate text into data that can be processed by the model. Models can only process numbers, so tokenizers need to convert our text inputs to numerical data.
#     - Word based
#     - Character based
#     - Subword based
#     - Byte-level BPE, as used in GPT-2
#     - WordPiece, as used in BERT
#     - SentencePiece or Unigram, as used in several multilingual models

# 2. Loading and Saving
# Loading and saving tokenizers is as simple as it is with models. Actually, it’s based on the same two methods: from_pretrained() and save_pretrained().
from transformers import BertTokenizer
tokenizer = BertTokenizer.from_pretrained("bert-base-cased")

# Similar to AutoModel, the AutoTokenizer class will grab the proper tokenizer class in the library based on the checkpoint name, and can be used directly with any checkpoint:
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")

tokens = tokenizer("Using a Transformer network is simple")
# print(tokens["input_ids"])
# Output:
# [101, 7993, 170, 13809, 23763, 2443, 1110, 3014, 102]

tokenizer.save_pretrained("/Users/suvnkr/Desktop/own/AI_Learning/transformersCourse/modelCheckpoints/BertModel")

from huggingface_hub import notebook_login

notebook_login()
tokenizer = AutoTokenizer.from_pretrained("/Users/suvnkr/Desktop/own/AI_Learning/transformersCourse/modelCheckpoints/BertModel")
tokenizer.push_to_hub("iamscratches-1")
tokenizer = AutoTokenizer.from_pretrained("iamscratches/iamscratches-1")

sequence = "Using a Transformer network is simple"
tokens = tokenizer.tokenize(sequence)

# print(tokens)
# Output:
# ['Using', 'a', 'Trans', '##former', 'network', 'is', 'simple']

ids = tokenizer.convert_tokens_to_ids(tokens)
encoder = tokenizer.encode(sequence)
# print(ids)
# print(encoder)
# Output:
# [7993, 170, 13809, 23763, 2443, 1110, 3014]
# [101, 7993, 170, 13809, 23763, 2443, 1110, 3014, 102]

decoded_string = tokenizer.decode([7993, 170, 11303, 1200, 2443, 1110, 3014])
# print(decoded_string)
# Output:
# Using a transformer network is simple

# Note that the decode method not only converts the indices back to tokens, but also groups together the tokens that were part of the same words to produce a readable sentence. 