# Spanish NLI pipeline
This pipeline makes it easier to develop and train NLI models automatically.

## Prerequisites
Make sure you have the following versions of CUDA and NVCC:
```
CUDA Version: 12.4
```
```
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2021 NVIDIA Corporation
Built on Thu_Nov_18_09:45:30_PST_2021
Cuda compilation tools, release 11.5, V11.5.119
Build cuda_11.5.r11.5/compiler.30672275_0
```
Also make sure you have python 3.11  and poetry installed in your machine.

## Instalation
First install the prerequisites with a process similar to [this one](https://www.cherryservers.com/blog/install-cuda-ubuntu), and then in a terminal go to the root of the project and install with poetry.
```
poetry install
```
Once the project is installed, activate the virtual environment with this command:
```
poetry shell
```
With the virtual environment activated you can execute the commands that complete the NLI pipeline and are in the following sections.


## Execution of extraction of pairs
Pairs are extracted from xml files in the Wikipedia dump format. You can use the processing found in notebooks/0_preprocessing to learn how to do it. These are de commands to execute pair extraction from each xml file, using a configuration file in the params folder and saving the output to a log file.

```
python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/esbooks__crawling.json" >& "logs/extraction/esbooks__crawling.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/esbooks__gutenberg.json" >& "logs/extraction/esbooks__gutenberg.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/escomments__suicide.json" >& "logs/extraction/escomments__suicide.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/escomments__youtube.json" >& "logs/extraction/escomments__youtube.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/esconversation__call.json" >& "logs/extraction/esconversation__call.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/esconversation__spanish_chinese.json" >& "logs/extraction/esconversation__spanish_chinese.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/eslegal__api_colombia.json" >& "logs/extraction/eslegal__api_colombia.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/eslegal__api_colombia.json" >& "logs/extraction/eslegal__api_colombia.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/eslegal__entrevistas_comision_verdad.json" >& "logs/extraction/eslegal__entrevistas_comision_verdad.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/eslegal__informes_analisis_comision_verdad.json" >& "logs/extraction/eslegal__informes_analisis_comision_verdad.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/eslegal__informes_casos_comision_verdad.json" >& "logs/extraction/eslegal__informes_casos_comision_verdad.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/eslegal__latam_news_xix.json" >& "logs/extraction/eslegal__latam_news_xix.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/eslegal__libros.json" >& "logs/extraction/eslegal__libros.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/eslegal__raw_google_colombian_spanish_speech.json" >& "logs/extraction/eslegal__raw_google_colombian_spanish_speech.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/eslegal__raw_historias_conflicto_armado_colombia.json" >& "logs/extraction/eslegal__raw_historias_conflicto_armado_colombia.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/eslegal__raw_reformas_salud_pension_2023.json" >& "logs/extraction/eslegal__raw_reformas_salud_pension_2023.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/eslegal__raw_reglamiento_aeronautico_colombiano.json" >& "logs/extraction/eslegal__raw_reglamiento_aeronautico_colombiano.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/eslegal__raw_sentencias_corte_colombia.json" >& "logs/extraction/eslegal__raw_sentencias_corte_colombia.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/eslegal__raw_sentencias_corte_colombia.json" >& "logs/extraction/eslegal__raw_sentencias_corte_colombia.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/esmedical__BVS.json" >& "logs/extraction/esmedical__BVS.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/esmedical__SPACC.json" >& "logs/extraction/esmedical__SPACC.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/esmedical__TEI_ES.json" >& "logs/extraction/esmedical__TEI_ES.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/esnews__colombian_news.json" >& "logs/extraction/esnews__colombian_news.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/esnews__colombian_news.json" >& "logs/extraction/esnews__colombian_news.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/esnews__contrast_it.json" >& "logs/extraction/esnews__contrast_it.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/esnews__spanish_pd_news.json" >& "logs/extraction/esnews__spanish_pd_news.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/estheses__Centro Interdisciplinario de Estudios sobre Desarrollo.json" >& "logs/extraction/estheses__Centro Interdisciplinario de Estudios sobre Desarrollo.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/estheses__Escuela de Gobierno Alberto Lleras Camargo.json" >& "logs/extraction/estheses__Escuela de Gobierno Alberto Lleras Camargo.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/estheses__Facultad de Administración.json" >& "logs/extraction/estheses__Facultad de Administración.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/estheses__Facultad de Arquitectura y Diseño.json" >& "logs/extraction/estheses__Facultad de Arquitectura y Diseño.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/estheses__Facultad de Arte y Humanidades.json" >& "logs/extraction/estheses__Facultad de Arte y Humanidades.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/estheses__Facultad de Ciencias Sociales.json" >& "logs/extraction/estheses__Facultad de Ciencias Sociales.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/estheses__Facultad de Ciencias.json" >& "logs/extraction/estheses__Facultad de Ciencias.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/estheses__Facultad de Derecho.json" >& "logs/extraction/estheses__Facultad de Derecho.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/estheses__Facultad de Economía.json" >& "logs/extraction/estheses__Facultad de Economía.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/estheses__Facultad de Educación.json" >& "logs/extraction/estheses__Facultad de Educación.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/estheses__Facultad de Ingeniería.json" >& "logs/extraction/estheses__Facultad de Ingeniería.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/estheses__Facultad de Medicina.json" >& "logs/extraction/estheses__Facultad de Medicina.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/estheses__Unknown.json" >& "logs/extraction/estheses__Unknown.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/esnews__eswikinews.json" >& "logs/extraction/esnews__eswikinews.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/esarticles__eswiki.json" >& "logs/extraction/esarticles__eswiki.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/escomments__tweets.json" >& "logs/extraction/escomments__tweets.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/esmedical__clinspen.json" >& "logs/extraction/esmedical__clinspen.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/esbooks__eltec.json" >& "logs/extraction/esbooks__eltec.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/esbooks__eswikibooks.json" >& "logs/extraction/esbooks__eswikibooks.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/estalks__TED.json" >& "logs/extraction/estalks__TED.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/esbooks__elchico.json" >& "logs/extraction/esbooks__elchico.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/escomments__reddit.json" >& "logs/extraction/escomments__reddit.log"

python -W ignore auto_nli/extraction/run.py --config-file "/data/TESIS/nli-refactor/params/extraction/esbooks__libreriaunal.json" >& "logs/extraction/esbooks__libreriaunal.log"
```

## Execution of train/val/test split
Training, validation and testing splits are made for each of the jsonl files generated in the extraction of pairs phase, with a command that reads a configuration file and saves the execution output to a log file.

```
python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/esbooks__crawling.json" >& "logs/train_test_split/esbooks__crawling.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/esbooks__gutenberg.json" >& "logs/train_test_split/esbooks__gutenberg.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/escomments__suicide.json" >& "logs/train_test_split/escomments__suicide.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/escomments__youtube.json" >& "logs/train_test_split/escomments__youtube.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/esconversation__call.json" >& "logs/train_test_split/esconversation__spanish_chinese.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/esconversation__spanish_chinese.json" >& "logs/train_test_split/esconversation__spanish_chinese.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/eslegal__api_colombia.json" >& "logs/train_test_split/eslegal__api_colombia.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/eslegal__entrevistas_comision_verdad.json" >& "logs/train_test_split/eslegal__entrevistas_comision_verdad.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/eslegal__informes_analisis_comision_verdad.json" >& "logs/train_test_split/eslegal__informes_analisis_comision_verdad.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/eslegal__informes_casos_comision_verdad.json" >& "logs/train_test_split/eslegal__informes_casos_comision_verdad.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/eslegal__latam_news_xix.json" >& "logs/train_test_split/eslegal__latam_news_xix.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/eslegal__libros.json" >& "logs/train_test_split/eslegal__libros.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/eslegal__raw_historias_conflicto_armado_colombia.json" >& "logs/train_test_split/eslegal__raw_historias_conflicto_armado_colombia.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/eslegal__raw_reformas_salud_pension_2023.json" >& "logs/train_test_split/eslegal__raw_reformas_salud_pension_2023.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/eslegal__raw_reglamiento_aeronautico_colombiano.json" >& "logs/train_test_split/eslegal__raw_reglamiento_aeronautico_colombiano.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/eslegal__raw_sentencias_corte_colombia.json" >& "logs/train_test_split/eslegal__raw_sentencias_corte_colombia.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/esmedical__BVS.json" >& "logs/train_test_split/esmedical__BVS.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/esmedical__SPACC.json" >& "logs/train_test_split/esmedical__SPACC.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/esmedical__TEI_ES.json" >& "logs/train_test_split/esmedical__TEI_ES.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/esnews__colombian_news.json" >& "logs/train_test_split/esnews__colombian_news.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/esnews__contrast_it.json" >& "logs/train_test_split/esnews__contrast_it.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/esnews__spanish_pd_news.json" >& "logs/train_test_split/esnews__spanish_pd_news.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/estheses__Centro Interdisciplinario de Estudios sobre Desarrollo.json" >& "logs/train_test_split/estheses__Centro Interdisciplinario de Estudios sobre Desarrollo.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/estheses__Escuela de Gobierno Alberto Lleras Camargo.json" >& "logs/train_test_split/estheses__Escuela de Gobierno Alberto Lleras Camargo.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/estheses__Facultad de Administración.json" >& "logs/train_test_split/estheses__Facultad de Administración.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/estheses__Facultad de Arquitectura y Diseño.json" >& "logs/train_test_split/estheses__Facultad de Arquitectura y Diseño.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/estheses__Facultad de Arte y Humanidades.json" >& "logs/train_test_split/estheses__Facultad de Arte y Humanidades.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/estheses__Facultad de Ciencias Sociales.json" >& "logs/train_test_split/estheses__Facultad de Ciencias Sociales.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/estheses__Facultad de Ciencias.json" >& "logs/train_test_split/estheses__Facultad de Ciencias.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/estheses__Facultad de Derecho.json" >& "logs/train_test_split/estheses__Facultad de Derecho.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/estheses__Facultad de Economía.json" >& "logs/train_test_split/estheses__Facultad de Economía.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/estheses__Facultad de Educación.json" >& "logs/train_test_split/estheses__Facultad de Educación.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/estheses__Facultad de Ingeniería.json" >& "logs/train_test_split/estheses__Facultad de Ingeniería.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/estheses__Facultad de Medicina.json" >& "logs/train_test_split/estheses__Facultad de Medicina.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/estheses__Unknown.json" >& "logs/train_test_split/estheses__Unknown.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/esnews__eswikinews.json" >& "logs/train_test_split/esnews__eswikinews.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/esarticles__eswiki.json" >& "logs/train_test_split/esarticles__eswiki.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/escomments__tweets.json" >& "logs/train_test_split/escomments__tweets.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/esmedical__clinspen.json" >& "logs/train_test_split/esmedical__clinspen.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/esbooks__eltec.json" >& "logs/train_test_split/esbooks__eltec.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/esbooks__eswikibooks.json" >& "logs/train_test_split/esbooks__eswikibooks.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/estalks__TED.json" >& "logs/train_test_split/estalks__TED.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/esbooks__elchico.json" >& "logs/train_test_split/esbooks__elchico.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/escomments__reddit.json" >& "logs/train_test_split/escomments__reddit.log"

python -W ignore auto_nli/train_test_split/run.py --config-file "/data/TESIS/nli-refactor/params/train_test_split/esbooks__libreriaunal.json" >& "logs/train_test_split/esbooks__libreriaunal.log"
```

## Dataset formation
All the individual splits from each dataset are merged using this command. To collect the list of corpora that can be used to generate the final dataset, the dataset_stats.csv file, execute the notebook `notebooks/2_train_test_split/dataset_stats/split_count`.ipynb. Then add a column `only_test` deciding whether to use the corpora in test only (TRUE, otherwise FALSE): 
```
python -W ignore auto_nli/split_merge/run.py --config-file "/data/TESIS/nli-refactor/params/split_merge/base_dataset.json" >& "/data/TESIS/nli-refactor/logs/split_merge/base_dataset.log"
```
## Evaluation and training
XGBoost Baseline and BERT models were trained with these commands, starting from the merged dataset, a configuration file and a log file as log output. XGBoost baseline is trained using XGB library, while BERT models are trained using a trainer from huggingfaces.

### Stress tests
Stress tests are generated from the base_dataset (Dataset formation) using the notebook `notebooks/3_stress_test/stress_test_generator.ipynb`

## Baseline evaluation
```
python -W ignore auto_nli/model/baseline/run.py --config-file "/data/TESIS/nli-refactor/params/model/baseline.json" >& "/data/TESIS/nli-refactor/logs/model/baseline.log"
```
## Roberta based models evaluation
These models were ran on a University server. As such, the GPU for the pytorch trainer was selected using the line 3 of the script: nli-refactor/auto_nli/model/bert_based/run.py. If you need to run the trainer to work in all the GPU available just comment this line.
```
python -W ignore auto_nli/model/bert_based/run.py --config-file "/home/jdrodriguezp1234/nli-refactor/params/model/roberta.json" >& "/home/jdrodriguezp1234/nli-refactor/logs/model/roberta.log"

python -W ignore auto_nli/model/bert_based/run.py --config-file "/home/jdrodriguezp1234/nli-refactor/params/model/roberta_annot.json" >& "/home/jdrodriguezp1234/nli-refactor/logs/model/roberta_annot.log"

python -W ignore auto_nli/model/bert_based/run.py --config-file "/home/jdrodriguezp1234/nli-refactor/params/model/xlmroberta.json" >& "/home/jdrodriguezp1234/nli-refactor/logs/model/xlmroberta.log"

python -W ignore auto_nli/model/bert_based/run.py --config-file "/home/jdrodriguezp1234/nli-refactor/params/model/xlmroberta_annot.json" >& "/home/jdrodriguezp1234/nli-refactor/logs/model/xlmroberta_annot.log"
```