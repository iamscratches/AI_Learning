from pathlib import Path
from transformers.utils import logging
logging.set_verbosity_error()
logging.disable_progress_bar()


from transformers import AutoModel

model = AutoModel.from_pretrained("bert-base-cased")

# The AutoModel class and its associates are actually simple wrappers designed to fetch the appropriate model architecture for a given checkpoint. It’s an “auto” class meaning it will guess the appropriate model architecture for you and instantiate the correct model class. However, if you know the type of model you want to use, you can use the class that defines its architecture directly:

from transformers import BertModel

model = BertModel.from_pretrained("bert-base-cased")


# 1. Loading and saving:
# Saving a model is as simple as saving a tokenizer. In fact, the models actually have the same save_pretrained() method, which saves the model’s weights and architecture configuration:

checkpoint_directory = Path(__file__).resolve().parents[3] / "modelCheckpoints" / "BertModel"
model.save_pretrained(checkpoint_directory)

# This will save two files to your disk:
# ls directory_on_my_computer         
#     config.json             model.safetensors

# If you look inside the config.json file, you’ll see all the necessary attributes needed to build the model architecture. This file also contains some metadata, such as where the checkpoint originated and what 🤗 Transformers version you were using when you last saved the checkpoint.

# The pytorch_model.safetensors file is known as the state dictionary; it contains all your model’s weights. The two files work together: the configuration file is needed to know about the model architecture, while the model weights are the parameters of the model.

# To reuse a saved model, use the from_pretrained() method again:
from transformers import AutoModel

model = AutoModel.from_pretrained(checkpoint_directory)

# A wonderful feature of the 🤗 Transformers library is the ability to easily share models and tokenizers with the community. To do this, make sure you have an account on Hugging Face. If you’re using a notebook, you can easily log in with this:
from huggingface_hub import notebook_login

notebook_login()
# access_token can be found in LLMCourse/.huggingface-token

# Then you can push the model to the Hub with the push_to_hub() method:
model.push_to_hub("iamscratches-1")

# This will upload the model files to the Hub, in a repository under your namespace named iamscratches-1. Then, anyone can load your model with the from_pretrained() method!
model = AutoModel.from_pretrained("iamscratches/iamscratches-1")

# You can do a lot more with the Hub API:
    # a. Push a model from a local repository
    # b.Update specific files without re-uploading everything
    # c. Add model cards to document the model’s abilities, limitations, known biases, etc.

# print(model)
# Output:
# BertModel(
#   (embeddings): BertEmbeddings(
#     (word_embeddings): Embedding(28996, 768, padding_idx=0)
#     (position_embeddings): Embedding(512, 768)
#     (token_type_embeddings): Embedding(2, 768)
#     (LayerNorm): LayerNorm((768,), eps=1e-12, elementwise_affine=True, bias=True)
#     (dropout): Dropout(p=0.1, inplace=False)
#   )
#   (encoder): BertEncoder(
#     (layer): ModuleList(
#       (0-11): 12 x BertLayer(
#         (attention): BertAttention(
#           (self): BertSelfAttention(
#             (query): Linear(in_features=768, out_features=768, bias=True)
#             (key): Linear(in_features=768, out_features=768, bias=True)
#             (value): Linear(in_features=768, out_features=768, bias=True)
#             (dropout): Dropout(p=0.1, inplace=False)
#           )
#           (output): BertSelfOutput(
#             (dense): Linear(in_features=768, out_features=768, bias=True)
#             (LayerNorm): LayerNorm((768,), eps=1e-12, elementwise_affine=True, bias=True)
#             (dropout): Dropout(p=0.1, inplace=False)
#           )
#         )
#         (intermediate): BertIntermediate(
#           (dense): Linear(in_features=768, out_features=3072, bias=True)
#           (intermediate_act_fn): GELUActivation()
#         )
#         (output): BertOutput(
#           (dense): Linear(in_features=3072, out_features=768, bias=True)
#           (LayerNorm): LayerNorm((768,), eps=1e-12, elementwise_affine=True, bias=True)
#           (dropout): Dropout(p=0.1, inplace=False)
#         )
#       )
#     )
#   )
#   (pooler): BertPooler(
#     (dense): Linear(in_features=768, out_features=768, bias=True)
#     (activation): Tanh()
#   )
# )
