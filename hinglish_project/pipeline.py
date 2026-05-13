"""
MAIN PIPELINE — Hinglish Code-Mixed Toxicity + Mental State Analyzer
Connects all 4 components into one end-to-end live demo.

Run:  python pipeline.py
"""

import os
import sys
import math
import re

# ── Path setup ──────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'hinglish_dataset.csv')

# ── Component imports ────────────────────────────────────────────────────────────
from c1_language_model import HinglishLM, preprocess, load_corpus, run_c1
from c2_word_analysis  import apply_regex, FSA, run_c2
from c3_naive_bayes    import NaiveBayes, tokenize, handle_negation, run_c3
from c4_ir_system      import InvertedIndex, BooleanRetrieval, TFIDF, expand_query, run_c4

import csv, random
from collections import Counter


# ── Banner ───────────────────────────────────────────────────────────────────────

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║   HINGLISH CODE-MIXED TOXICITY + MENTAL STATE ANALYZER       ║
║   NLP Capstone Project  |  6th Semester                      ║
║                                                              ║
║   Pipeline:  C1 Language Model  →  C2 Word Analysis          ║
║              C3 Naive Bayes     →  C4 IR System              ║
╚══════════════════════════════════════════════════════════════╝
"""


# ── Full component run (for teacher demo) ────────────────────────────────────────

def run_all_components():
    print(BANNER)
    print("  Running all 4 components on the Hinglish dataset...\n")

    lm, train_set, test_set = run_c1(DATA_PATH)
    input("\n  [Press ENTER to continue → Component 2] ")

    run_c2(DATA_PATH)
    input("\n  [Press ENTER to continue → Component 3] ")

    nb_tox, nb_sent = run_c3(DATA_PATH)
    input("\n  [Press ENTER to continue → Component 4] ")

    idx, tfidf_model = run_c4(DATA_PATH)
    input("\n  [Press ENTER to start LIVE DEMO] ")

    return lm, nb_tox, nb_sent, idx, tfidf_model


# ── Live interactive demo ────────────────────────────────────────────────────────

def live_demo(lm, nb_tox, nb_sent, idx, tfidf_model):
    """
    One input → all 4 component outputs in sequence.
    This is what you show the teacher live.
    """
    print("\n" + "═"*65)
    print("  LIVE DEMO — Type any Hinglish / English message")
    print("  Type 'quit' to exit")
    print("═"*65)

    # Preload sample sentences for quick demo
    DEMO_INPUTS = [
        "yaar main bahut thaka hoon kuch nahi hai mere paas",
        "pagal tu kuch kaam ka nahi hai ",
        "bhai aaj mast din tha bahut accha laga",
        "please koi baat karo mere se bohot bura lag raha hai",
        "banda hai ya janwar nikal yahan se idiot",
    ]

    print("\n  Quick-pick examples (type the number or write your own):")
    for i, ex in enumerate(DEMO_INPUTS, 1):
        print(f"  [{i}] {ex}")
    print()

    while True:
        user_input = input("  Enter message (or 1-5 for examples): ").strip()
        if user_input.lower() == 'quit':
            print("\n  Demo ended. Thank you!\n")
            break
        if user_input in ('1','2','3','4','5'):
            user_input = DEMO_INPUTS[int(user_input)-1]
            print(f"  → {user_input}")

        if not user_input:
            continue

        print("\n" + "─"*65)

        # ── C1: Perplexity ────────────────────────────────────────────────────
        tokens   = preprocess(user_input)
        bigrams  = list(zip(['<s>'] + tokens, tokens + ['</s>']))
        log_prob = 0
        for w1, w2 in bigrams:
            p = lm.bigram_prob_smoothed(w1, w2)
            log_prob += math.log2(p) if p > 0 else math.log2(1e-10)
        perplexity = 2 ** (-log_prob / max(len(bigrams), 1))

        print(f"  C1 │ Language Model")
        print(f"     │ Tokens    : {tokens}")
        print(f"     │ Perplexity: {perplexity:.2f}  "
              f"({'High — unusual/emotional language' if perplexity > 200 else 'Normal range'})")

        # ── C2: Word Analysis ─────────────────────────────────────────────────
        regex_hits = apply_regex(user_input)
        fsa_result = FSA().run(user_input)

        print(f"\n  C2 │ Word Analysis")
        print(f"     │ Devanagari tokens : {regex_hits.get('devanagari', []) or 'None'}")
        print(f"     │ Distress signals  : {regex_hits.get('distress_signal', []) or 'None'}")
        print(f"     │ Toxic slang       : {regex_hits.get('toxic_slang', []) or 'None'}")
        print(f"     │ FSA result        : {fsa_result['final_state']}  "
              f"| Code-switches: {fsa_result['code_switches']}  "
              f"| Hinglish: {'YES' if fsa_result['accepted'] else 'NO'}")

        # ── C3: Classification ────────────────────────────────────────────────
        tox_class, tox_scores  = nb_tox.predict(user_input)
        sent_class, sent_scores = nb_sent.predict(user_input)

        print(f"\n  C3 │ Naive Bayes Classification")
        print(f"     │ Toxicity class : {tox_class}")
        print(f"     │ Log scores     : ", end="")
        for cls, sc in tox_scores.items():
            print(f"{cls}={sc:.1f}  ", end="")
        print()
        print(f"     │ Sentiment      : {sent_class}")

        # Negation check
        neg_tokens = handle_negation(tokenize(user_input))
        neg_found  = [t for t in neg_tokens if t.startswith('NOT_')]
        if neg_found:
            print(f"     │ Negation found : {neg_found}  → polarity flipped")

        # ── C4: IR Retrieval ──────────────────────────────────────────────────
        query_tokens       = tokenize(user_input)
        expanded, synonyms = expand_query(query_tokens)

        ranked = tfidf_model.rank(expanded, top_k=3)

        print(f"\n  C4 │ Information Retrieval")
        print(f"     │ Query expanded  : +{synonyms[:4]}")
        print(f"     │ Top-3 similar messages:")
        for rank, (did, score) in enumerate(ranked, 1):
            doc = idx.documents[did]
            print(f"     │   [{rank}] [{doc['label']:<10}] "
                  f"score={score:.4f}  '{doc['text'][:45]}'")

        # ── Summary ───────────────────────────────────────────────────────────
        print(f"\n  ┌─ PIPELINE SUMMARY ──────────────────────────────────────┐")
        print(f"  │  Input      : '{user_input[:50]}'")
        print(f"  │  Perplexity : {perplexity:.1f}")
        print(f"  │  Hinglish   : {'YES' if fsa_result['accepted'] else 'NO'}"
              f"  | Code-switches: {fsa_result['code_switches']}")
        print(f"  │  Class      : {tox_class}  |  Sentiment: {sent_class}")
        print(f"  │  Retrieved  : {len(ranked)} similar messages from corpus")
        print(f"  └─────────────────────────────────────────────────────────┘")
        print()


# ── Lightweight model loader (for live demo only — skips full output) ────────────

def load_models_quietly():
    """Load all models without printing full component output."""
    import csv, random

    rows = []
    with open(DATA_PATH, encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    texts    = [r['text']      for r in rows]
    tox_lbls = [r['label']     for r in rows]
    snt_lbls = [r['sentiment'] for r in rows]

    random.seed(42)
    combined = list(zip(texts, tox_lbls, snt_lbls))
    random.shuffle(combined)
    texts, tox_lbls, snt_lbls = zip(*combined)
    split = int(0.8 * len(texts))

    # C1
    sentences = load_corpus(DATA_PATH)
    lm = HinglishLM()
    lm.train(sentences[:int(0.8 * len(sentences))])

    # C3
    nb_tox = NaiveBayes('toxicity')
    nb_tox.train(list(texts[:split]), list(tox_lbls[:split]))
    nb_sent = NaiveBayes('sentiment')
    nb_sent.train(list(texts[:split]), list(snt_lbls[:split]))

    # C4
    idx = InvertedIndex()
    idx.build(rows)
    tfidf_model = TFIDF(idx)

    return lm, nb_tox, nb_sent, idx, tfidf_model


# ── Entry point ──────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print(BANNER)
    print("  Select mode:")
    print("  [1] Full demo (show all components + live input)")
    print("  [2] Live input only (fast — just the demo)")
    print("  [3] Show all component outputs only (no live input)\n")

    choice = input("  Enter 1, 2, or 3: ").strip()

    if choice == '1':
        lm, nb_tox, nb_sent, idx, tfidf_model = run_all_components()
        live_demo(lm, nb_tox, nb_sent, idx, tfidf_model)

    elif choice == '2':
        print("\n  Loading models quietly...")
        lm, nb_tox, nb_sent, idx, tfidf_model = load_models_quietly()
        print("  Models loaded. Starting live demo.\n")
        live_demo(lm, nb_tox, nb_sent, idx, tfidf_model)

    elif choice == '3':
        run_c1(DATA_PATH)
        run_c2(DATA_PATH)
        run_c3(DATA_PATH)
        run_c4(DATA_PATH)
        print("\n\n  All components complete.\n")

    else:
        print("  Invalid choice. Running full demo by default.")
        lm, nb_tox, nb_sent, idx, tfidf_model = run_all_components()
        live_demo(lm, nb_tox, nb_sent, idx, tfidf_model)
