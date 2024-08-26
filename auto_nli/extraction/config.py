import os
import re


# Wikipedia namespaces
acceptedNamespaces = ['w', 'wiktionary', 'wikt']

# Re to extract html tags
tagRE = re.compile(r'(.*?)<(/?\w+)[^>]*>(?:([^<]*)(<.*?>)?)?')

# Decimal point regex
DEC_POINT_PATTERN = "[0-9]\.[0-9]"
# Decimal point temp replacement (to avoid splitting numbers)
DEC_REPLACEMENT = "{|DECPOINTREPL|}"

# CPU count for parallel processes
CPU_COUNT = os.cpu_count()

# Default number of pairments for a sentence
# If zero or less take all the sentences not in the same paragraph
NEUTRAL_PAIRS_PER_SENTENCE = -1.0

# Spacy batch size
SPACY_BATCH_SIZE = 1000