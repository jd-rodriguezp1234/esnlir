# NLI pipeline
This pipeline makes it easier to develop and train NLI models automatically.

## Execution of extraction of pairs
python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/eswikinews.json" >& "logs/extraction/eswikinews.log"
