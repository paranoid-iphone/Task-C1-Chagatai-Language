Cadence evaluation on C1 data
=============================

Goal
----
This additional experiment evaluates ai4bharat/Cadence on the same 10
no-punctuation Uyghur fragments used in the C1 TurkicNLP experiment.

Method
------
The script eval_cadence_on_c1.py reads c1_results_v2.csv, selects only the
no_punctuation rows, restores punctuation with Cadence, splits the restored
text by sentence-ending punctuation, and compares predicted internal sentence
boundaries against the original reference boundaries.

Run
---
Cadence is a gated Hugging Face model. Before running, accept access to:
https://huggingface.co/ai4bharat/Cadence

Then install and run:

    python -m pip install cadence-punctuation "transformers>=4.51.3,<5"
    hf auth login
    python eval_cadence_on_c1.py --input c1_results_v2.csv

Results
-------
Model              Examples  Correct  Missed  Extra  Precision  Recall  F1
ai4bharat/Cadence  10        5        35      238    0.021      0.125   0.035

Comparison with TurkicNLP no_punctuation:

Model                    Correct  Missed  Extra  Precision  Recall  F1
TurkicNLP no_punctuation 4        36      15     0.211      0.100   0.136
Cadence                  5        35      238    0.021      0.125   0.035

Conclusion
----------
Cadence found one more correct boundary than TurkicNLP in the no-punctuation
setting, but it produced many more false boundaries: 238 extra boundaries
against 15 for TurkicNLP. This makes precision and F1 much worse. The result is
expected because Cadence is a multilingual punctuation restoration model for
English and Indic languages, while Uyghur is not officially supported.
