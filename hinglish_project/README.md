# Hinglish Code-Mixed Toxicity + Mental State Analyzer

**NLP Capstone Project | 6th Semester | 50 Marks**

## What It Does

A 4-component NLP pipeline that analyzes Hinglish (Hindi+English code-mixed) text and outputs:
- Language model perplexity score (unusual/emotional language detection)
- Word-level analysis (Devanagari regex, FSA language-switch detection, POS tags)
- Toxicity classification: **Toxic / Neutral / Distressed** (Naive Bayes from scratch)
- Sentiment: **Positive / Negative / Neutral**
- Similar message retrieval via TF-IDF + WordNet expansion

## Setup (2 minutes)

```bash
pip install nltk
python pipeline.py
```

That's it. No other dependencies.

## Example

```
Input:  "yaar main bahut thaka hoon koi nahi hai"

C1  Perplexity : 312.4  (High — unusual/emotional language)
C2  Distress   : ['nahi']  | FSA: Hinglish=YES, Code-switches=2
C3  Class      : Distressed | Sentiment: Negative
C3  Negation   : NOT_hai detected → polarity adjusted
C4  Retrieved  : 3 similar distressed messages from corpus
```

## Project Structure

```
hinglish_project/
├── data/
│   └── hinglish_dataset.csv     # 160 labelled Hinglish sentences
├── c1_language_model.py          # Bigram LM + Laplace smoothing + perplexity
├── c2_word_analysis.py           # Regex + FSA + POS + CFG
├── c3_naive_bayes.py             # NB from scratch + sentiment + negation
├── c4_ir_system.py               # Inverted index + Boolean + TF-IDF + WordNet
├── pipeline.py                   # End-to-end demo (run this)
├── requirements.txt
└── README.md
```

## Run Modes

```bash
python pipeline.py
# Choose:
# [1] Full demo — shows all component outputs + live input
# [2] Live input only — fast demo mode
# [3] Component outputs only — no live input
```

## NLP Domain: Hinglish Code-Mixing

Over 150 million Indians communicate in Hinglish — mixing Hindi and English in the same sentence.
Standard NLP tools fail on this language. This project addresses:
1. Same word in two scripts: "nahi" (Roman) vs "नहीं" (Devanagari)
2. No fixed word order in Hindi clauses
3. Slang and informal vocabulary not in any dictionary

## Rubric Coverage

| Component | Criterion | Target |
|-----------|-----------|--------|
| C1 | Language Model | 10/10 |
| C2 | Word Analysis | 10/10 |
| C3 | Naive Bayes | 10/10 |
| C4 | IR System | 10/10 |
| C5 | Report + Demo | 10/10 |
