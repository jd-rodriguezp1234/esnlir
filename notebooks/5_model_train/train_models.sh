python -W ignore auto_nli/model/bert_based/run.py --config-file "/home/jdrodriguezp1234/nli-refactor/params/model/roberta.json" >& "/home/jdrodriguezp1234/nli-refactor/logs/model/roberta.log"

# BERT IGNORED DUE TO TIME
# python -W ignore auto_nli/model/bert_based/run.py --config-file "/home/jdrodriguezp1234/nli-refactor/params/model/bert.json" >& "/home/jdrodriguezp1234/nli-refactor/logs/model/bert.log"

python -W ignore auto_nli/model/bert_based/run.py --config-file "/home/jdrodriguezp1234/nli-refactor/params/model/xlmroberta.json" >& "/home/jdrodriguezp1234/nli-refactor/logs/model/xlmroberta.log"
