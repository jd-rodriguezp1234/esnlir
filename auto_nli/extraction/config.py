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

CPU_COUNT = os.cpu_count()
