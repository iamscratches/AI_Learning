from transformers import pipeline
from transformers.utils import logging
logging.set_verbosity_error()
logging.disable_progress_bar()


camembert_fill_mask = pipeline("fill-mask", model="camembert-base")
results = camembert_fill_mask("Le chat est sur le <mask>.")
# print(results)
# Output:
# [{'score': 0.11290401220321655, 'token': 1234, 'token_str': 'chat', 'sequence': 'Le chat est sur le chat .'}, {'score': 0.0879264622926712, 'token': 4910, 'token_str': 'canapé', 'sequence': 'Le chat est sur le canapé .'}, {'score': 0.06404678523540497, 'token': 1049, 'token_str': 'bureau', 'sequence': 'Le chat est sur le bureau .'}, {'score': 0.06068097800016403, 'token': 132, 'token_str': 'site', 'sequence': 'Le chat est sur le site .'}, {'score': 0.03227254003286362, 'token': 5842, 'token_str': 'balcon', 'sequence': 'Le chat est sur le balcon .'}]

bengali_fill_mask = pipeline("fill-mask", model="CobuildX-AI/InDIM-small", trust_remote_code=True)
results = bengali_fill_mask("Apni kemon [MASK], amar naam [MASK].")
# print(results)
# Output:
# [[{'score': 0.04116251319646835, 'token': 16516, 'token_str': 'ache', 'sequence': '[CLS] Apni kemon ache , amar naam[MASK] .[SEP]'}, {'score': 0.03912113234400749, 'token': 1458, 'token_str': 'kore', 'sequence': '[CLS] Apni kemon kore , amar naam[MASK] .[SEP]'}, {'score': 0.03912053629755974, 'token': 12043, 'token_str': 'dekhe', 'sequence': '[CLS] Apni kemon dekhe , amar naam[MASK] .[SEP]'}, {'score': 0.021011969074606895, 'token': 13438, 'token_str': 'chan', 'sequence': '[CLS] Apni kemon chan , amar naam[MASK] .[SEP]'}, {'score': 0.018393851816654205, 'token': 33144, 'token_str': 'korche', 'sequence': '[CLS] Apni kemon korche , amar naam[MASK] .[SEP]'}], [{'score': 0.03343900293111801, 'token': 16516, 'token_str': 'ache', 'sequence': '[CLS] Apni kemon[MASK] , amar naam ache .[SEP]'}, {'score': 0.03136920928955078, 'token': 4338, 'token_str': 'nei', 'sequence': '[CLS] Apni kemon[MASK] , amar naam nei .[SEP]'}, {'score': 0.025759350508451462, 'token': 2167, 'token_str': 'amar', 'sequence': '[CLS] Apni kemon[MASK] , amar naam amar .[SEP]'}, {'score': 0.016750549897551537, 'token': 12043, 'token_str': 'dekhe', 'sequence': '[CLS] Apni kemon[MASK] , amar naam dekhe .[SEP]'}, {'score': 0.01380503922700882, 'token': 18610, 'token_str': 'bhalo', 'sequence': '[CLS] Apni kemon[MASK] , amar naam bhalo .[SEP]'}]]

# You can also instantiate the checkpoint using the model architecture directly:
from transformers import CamembertTokenizer, CamembertForMaskedLM

tokenizer = CamembertTokenizer.from_pretrained("camembert-base")
model = CamembertForMaskedLM.from_pretrained("camembert-base")

# However, we recommend using the Auto* classes instead, as these are by design architecture-agnostic. While the previous code sample limits users to checkpoints loadable in the CamemBERT architecture, using the Auto* classes makes switching checkpoints simple:

from transformers import AutoTokenizer, AutoModelForMaskedLM

tokenizer = AutoTokenizer.from_pretrained("camembert-base")
model = AutoModelForMaskedLM.from_pretrained("camembert-base")

# When using a pretrained model, make sure to check how it was trained, on which datasets, its limits, and its biases. All of this information should be indicated on its model card.