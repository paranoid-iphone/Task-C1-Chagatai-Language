C1 TurkicNLP experiment v2
==========================

Purpose
-------
The experiment checks how TurkicNLP StanzaTokenizer segments Uyghur text into
sentences, especially after sentence-ending punctuation and line breaks are
removed. This is a proxy experiment for later work with Chagatai texts, where
modern punctuation is often absent.

Files
-----
- c1_turkicnlp_experiment_v2.py: experiment script.
- c1_results_v2.csv: detailed results for 10 text fragments and both modes.
- c1_summary_v2.csv: aggregated precision, recall and F1 by mode.
- C1_TurkicNLP_report_v2.docx: short report with method, results and conclusion.

Dependencies
------------
Install dependencies:

    python -m pip install datasets stanza
    python -m pip install https://github.com/turkic-nlp/turkicnlp/archive/refs/heads/main.zip

Run
---
Basic run on 10 examples:

    python c1_turkicnlp_experiment_v2.py

Run on 50 examples:

    python c1_turkicnlp_experiment_v2.py --max-examples 50 --output c1_results_50.csv --summary-output c1_summary_50.csv

Run only the no-punctuation mode:

    python c1_turkicnlp_experiment_v2.py --modes no_punctuation

Result Summary
--------------
The experiment was run on 10 rows from Uyghur-Corpus/Uyghur-Corpus. Each
fragment contains 5 reference sentences, so each example has 4 internal
sentence boundaries.

Mode            Examples  Correct  Missed  Extra  Precision  Recall  F1
no_punctuation  10        4        36      15     0.211      0.100   0.136
punctuated      10        40       0       11     0.784      1.000   0.879

Conclusion
----------
With punctuation preserved, StanzaTokenizer finds all reference boundaries, but
adds some extra boundaries. After sentence-ending punctuation is removed, the
quality drops sharply: only 4 of 40 reference boundaries are recovered. For
Chagatai-like text without modern punctuation, the standard TurkicNLP
StanzaTokenizer is therefore not enough on its own; a rule-based or hybrid
boundary detector should be tested next.
