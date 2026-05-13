"""
COMPONENT 1: Language Model
Builds Unigram and Bigram Language Models on Hinglish text
with Laplace smoothing and perplexity computation.
"""

import math
import re
from collections import Counter, defaultdict


# ── Preprocessing ──────────────────────────────────────────────────────────────

def preprocess(text):
    """Lowercase Roman text, keep Devanagari, remove punctuation."""
    text = text.lower()
    text = re.sub(r'[^\w\s\u0900-\u097F]', '', text)   # keep Devanagari
    tokens = text.split()
    return tokens


def load_corpus(filepath):
    import csv
    sentences = []
    with open(filepath, encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            sentences.append(row['text'])
    return sentences


# ── Language Model ──────────────────────────────────────────────────────────────

class HinglishLM:
    def __init__(self):
        self.unigram_counts = Counter()
        self.bigram_counts  = defaultdict(Counter)
        self.vocab          = set()
        self.total_tokens   = 0

    def train(self, sentences):
        for sent in sentences:
            tokens = ['<s>'] + preprocess(sent) + ['</s>']
            self.unigram_counts.update(tokens)
            self.total_tokens += len(tokens)
            self.vocab.update(tokens)
            for i in range(len(tokens) - 1):
                self.bigram_counts[tokens[i]][tokens[i+1]] += 1

    # MLE probabilities
    def unigram_prob(self, word):
        return self.unigram_counts[word] / self.total_tokens

    def bigram_prob_mle(self, w1, w2):
        if self.unigram_counts[w1] == 0:
            return 0
        return self.bigram_counts[w1][w2] / self.unigram_counts[w1]

    # Laplace (Add-One) smoothed bigram probability
    def bigram_prob_smoothed(self, w1, w2):
        V = len(self.vocab)
        numerator   = self.bigram_counts[w1][w2] + 1
        denominator = self.unigram_counts[w1] + V
        return numerator / denominator

    # Perplexity on a list of test sentences
    def perplexity(self, sentences, smoothed=True):
        log_prob = 0
        N = 0
        for sent in sentences:
            tokens = ['<s>'] + preprocess(sent) + ['</s>']
            for i in range(len(tokens) - 1):
                if smoothed:
                    p = self.bigram_prob_smoothed(tokens[i], tokens[i+1])
                else:
                    p = self.bigram_prob_mle(tokens[i], tokens[i+1])
                    if p == 0:
                        p = 1e-10   # avoid log(0)
                log_prob += math.log2(p)
                N += 1
        return 2 ** (-log_prob / N) if N > 0 else float('inf')

    # ── NLP Challenges (Domain Insight for Report) ──────────────────────────────
    def identify_nlp_challenges(self, sentences):
        all_tokens = []
        devanagari_tokens = []
        roman_hindi = []
        roman_pattern = re.compile(r'\b(nahi|hoon|kya|yaar|bhai|theek|mast|bahut|koi|mere|tera|sala|aaj)\b')

        for sent in sentences:
            tokens = preprocess(sent)
            all_tokens.extend(tokens)
            for t in tokens:
                if re.search(r'[\u0900-\u097F]', t):
                    devanagari_tokens.append(t)
                if roman_pattern.match(t):
                    roman_hindi.append(t)

        return {
            'total_tokens'    : len(all_tokens),
            'unique_vocab'    : len(set(all_tokens)),
            'devanagari_tokens': list(set(devanagari_tokens))[:10],
            'roman_hindi_words': list(set(roman_hindi))[:10],
            'challenges': [
                "Same word exists in two scripts: 'nahi' (Roman) vs 'नहीं' (Devanagari) — treated as different tokens by standard tokenisers.",
                "No fixed word order: 'main thaka hoon' and 'thaka hoon main' mean the same — CFG must handle both.",
                "Slang and code-mixing: words like 'mast','yaar','sala' not in any English or Hindi dictionary."
            ]
        }


# ── Comparison Table (for report / demo) ───────────────────────────────────────

def smoothing_comparison_table(lm, sample_bigrams):
    print("\n" + "="*65)
    print("  BIGRAM PROBABILITY: MLE vs LAPLACE SMOOTHED")
    print("="*65)
    print(f"  {'Bigram':<25} {'MLE':>12} {'Smoothed':>12}")
    print("-"*65)
    for w1, w2 in sample_bigrams:
        mle  = lm.bigram_prob_mle(w1, w2)
        smth = lm.bigram_prob_smoothed(w1, w2)
        print(f"  ('{w1}', '{w2}'){'':<{20-len(w1)-len(w2)}} {mle:>12.6f} {smth:>12.6f}")
    print("="*65)


def run_c1(filepath):
    print("\n" + "█"*65)
    print("  COMPONENT 1 — LANGUAGE MODEL")
    print("█"*65)

    sentences = load_corpus(filepath)

    # 80/20 train-test split
    split     = int(0.8 * len(sentences))
    train_set = sentences[:split]
    test_set  = sentences[split:]

    lm = HinglishLM()
    lm.train(train_set)

    print(f"\n  Training sentences : {len(train_set)}")
    print(f"  Test sentences     : {len(test_set)}")
    print(f"  Vocabulary size    : {len(lm.vocab)}")
    print(f"  Total tokens       : {lm.total_tokens}")

    # Smoothing comparison
    sample_bigrams = [
        ('main', 'thaka'),
        ('koi', 'nahi'),
        ('bahut', 'bura'),
        ('yaar', 'chill'),
        ('please', 'help'),
    ]
    smoothing_comparison_table(lm, sample_bigrams)

    # Perplexity
    ppl_raw     = lm.perplexity(test_set, smoothed=False)
    ppl_smoothed = lm.perplexity(test_set, smoothed=True)
    print(f"\n  Perplexity WITHOUT smoothing : {ppl_raw:.2f}")
    print(f"  Perplexity WITH smoothing    : {ppl_smoothed:.2f}")
    print(f"  Improvement                  : {ppl_raw - ppl_smoothed:.2f} points\n")

    # NLP challenges
    insights = lm.identify_nlp_challenges(sentences)
    print("  DOMAIN INSIGHTS — Hinglish NLP Challenges")
    print("-"*65)
    for i, ch in enumerate(insights['challenges'], 1):
        print(f"  {i}. {ch}")
    print(f"\n  Devanagari tokens found : {insights['devanagari_tokens']}")
    print(f"  Roman Hindi words found : {insights['roman_hindi_words']}")

    return lm, train_set, test_set
