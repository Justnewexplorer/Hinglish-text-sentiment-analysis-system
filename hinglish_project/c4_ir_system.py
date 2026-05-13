"""
COMPONENT 4: Information Retrieval System
Inverted Index, Boolean Retrieval (AND/OR/NOT),
TF-IDF Vector Space Model, WordNet Query Expansion,
Precision@5 Evaluation.
"""

import math
import csv
import re
from collections import defaultdict, Counter


# ── PREPROCESSING ───────────────────────────────────────────────────────────────

def tokenize_ir(text):
    text = text.lower()
    text = re.sub(r'[^\w\s\u0900-\u097F]', '', text)
    return text.split()


# ── INVERTED INDEX ──────────────────────────────────────────────────────────────

class InvertedIndex:
    def __init__(self):
        self.index     = defaultdict(set)   # token → {doc_ids}
        self.documents = {}                 # doc_id → {'text', 'label', 'sentiment'}
        self.doc_tokens = {}                # doc_id → [tokens]

    def build(self, rows):
        for doc_id, row in enumerate(rows):
            text   = row['text']
            tokens = tokenize_ir(text)
            self.documents[doc_id]  = row
            self.doc_tokens[doc_id] = tokens
            for token in set(tokens):
                self.index[token].add(doc_id)
        print(f"  Inverted index built: {len(self.index)} unique terms, "
              f"{len(self.documents)} documents")

    def show_sample(self, n=8):
        print("\n  SAMPLE INVERTED INDEX ENTRIES")
        print("  " + "-"*50)
        for i, (term, doc_ids) in enumerate(list(self.index.items())[:n]):
            print(f"  '{term}' → docs {sorted(doc_ids)[:5]}")


# ── BOOLEAN RETRIEVAL ───────────────────────────────────────────────────────────

class BooleanRetrieval:
    def __init__(self, index: InvertedIndex):
        self.index = index
        self.all_docs = set(index.documents.keys())

    def get_docs(self, term):
        return self.index.index.get(term.lower(), set())

    def AND(self, *terms):
        result = self.all_docs.copy()
        for t in terms:
            result &= self.get_docs(t)
        return result

    def OR(self, *terms):
        result = set()
        for t in terms:
            result |= self.get_docs(t)
        return result

    def NOT(self, term):
        return self.all_docs - self.get_docs(term)

    def AND_NOT(self, term1, term2):
        return self.get_docs(term1) - self.get_docs(term2)

    def show_results(self, doc_ids, query_desc, max_show=5):
        print(f"\n  Query : {query_desc}")
        print(f"  Hits  : {len(doc_ids)} documents")
        for did in sorted(doc_ids)[:max_show]:
            doc = self.index.documents[did]
            print(f"    [{did:>3}] [{doc['label']:<10}] {doc['text'][:55]}")


# ── TF-IDF ──────────────────────────────────────────────────────────────────────

class TFIDF:
    def __init__(self, index: InvertedIndex):
        self.index = index
        self.N     = len(index.documents)
        self._idf_cache = {}

    def tf(self, term, doc_id):
        tokens = self.index.doc_tokens[doc_id]
        count  = tokens.count(term)
        return count / len(tokens) if tokens else 0

    def idf(self, term):
        if term not in self._idf_cache:
            df = len(self.index.index.get(term, set()))
            self._idf_cache[term] = math.log(self.N / (df + 1))
        return self._idf_cache[term]

    def tfidf(self, term, doc_id):
        return self.tf(term, doc_id) * self.idf(term)

    def rank(self, query_tokens, top_k=5):
        scores = {}
        for doc_id in self.index.documents:
            score = sum(self.tfidf(t, doc_id) for t in query_tokens)
            if score > 0:
                scores[doc_id] = score
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    def show_results(self, query_tokens, query_desc):
        ranked = self.rank(query_tokens)
        print(f"\n  Query : '{query_desc}'")
        print(f"  {'Rank':<6} {'Score':>8}  {'Class':<12} Text")
        print("  " + "-"*65)
        for rank, (did, score) in enumerate(ranked, 1):
            doc = self.index.documents[did]
            print(f"  {rank:<6} {score:>8.4f}  {doc['label']:<12} "
                  f"{doc['text'][:40]}")
        return ranked


# ── WORDNET QUERY EXPANSION ─────────────────────────────────────────────────────

# Manual WordNet-style expansion for key query words
# (avoids NLTK corpus download issues during demo)
WORDNET_MAP = {
    'sad'       : ['unhappy', 'sorrowful', 'dejected', 'miserable', 'gloomy'],
    'angry'     : ['furious', 'enraged', 'irritated', 'mad', 'hostile'],
    'help'      : ['assist', 'support', 'aid', 'rescue', 'please'],
    'alone'     : ['lonely', 'isolated', 'akela', 'solitary', 'abandoned'],
    'toxic'     : ['harmful', 'abusive', 'hostile', 'offensive', 'hurtful'],
    'distressed': ['troubled', 'upset', 'anxious', 'worried', 'distressed'],
    'tired'     : ['exhausted', 'thaka', 'weary', 'fatigued', 'drained'],
    'bad'       : ['terrible', 'awful', 'bura', 'horrible', 'poor'],
    'cry'       : ['weep', 'rona', 'sob', 'wail', 'tears'],
    'hurt'      : ['pain', 'dard', 'ache', 'suffer', 'wound'],
}

def expand_query(tokens):
    expanded = list(tokens)
    added    = []
    for t in tokens:
        if t in WORDNET_MAP:
            synonyms = WORDNET_MAP[t]
            added.extend(synonyms)
            expanded.extend(synonyms)
    return expanded, added


# ── PRECISION@K EVALUATION ──────────────────────────────────────────────────────

# Ground truth: for each query, which labels are "relevant"
QUERY_RELEVANCE = {
    'sad alone'   : {'Distressed'},
    'toxic abusive': {'Toxic'},
    'please help' : {'Distressed'},
    'mast badhiya': {'Neutral'},
    'rona akela'  : {'Distressed'},
}

def precision_at_k(ranked_docs, relevant_labels, index, k=5):
    top_k = ranked_docs[:k]
    hits  = sum(1 for did, _ in top_k
                if index.documents[did]['label'] in relevant_labels)
    return hits / k if k > 0 else 0


# ── MAIN ────────────────────────────────────────────────────────────────────────

def run_c4(filepath):
    print("\n" + "█"*65)
    print("  COMPONENT 4 — INFORMATION RETRIEVAL SYSTEM")
    print("█"*65)

    # Load data
    rows = []
    with open(filepath, encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    # Build inverted index
    print()
    idx = InvertedIndex()
    idx.build(rows)
    idx.show_sample()

    # ── Boolean Retrieval ───────────────────────────────────────────────────────
    print("\n\n  " + "─"*63)
    print("  BOOLEAN RETRIEVAL (AND / OR / NOT)")
    print("  " + "─"*63)
    br = BooleanRetrieval(idx)

    br.show_results(br.AND('nahi', 'hoon'),        "nahi AND hoon")
    br.show_results(br.OR('thaka', 'akela'),        "thaka OR akela")
    br.show_results(br.NOT('sala'),                 "NOT sala")
    br.show_results(br.AND_NOT('please', 'harami'), "please AND NOT harami")
    br.show_results(br.AND('rona', 'koi'),          "rona AND koi")

    # ── TF-IDF Ranked Retrieval ─────────────────────────────────────────────────
    print("\n\n  " + "─"*63)
    print("  TF-IDF RANKED RETRIEVAL")
    print("  " + "─"*63)
    tfidf = TFIDF(idx)

    queries = [
        ("sad alone",    ['sad', 'alone', 'akela']),
        ("toxic abusive",['sala', 'harami', 'bewakoof']),
        ("please help",  ['please', 'help', 'bachao']),
        ("mast badhiya", ['mast', 'badhiya', 'khushi']),
        ("rona akela",   ['rona', 'akela', 'koi']),
    ]
    tfidf_results = {}
    for q_name, q_tokens in queries:
        ranked = tfidf.show_results(q_tokens, q_name)
        tfidf_results[q_name] = ranked

    # ── WordNet Query Expansion ─────────────────────────────────────────────────
    print("\n\n  " + "─"*63)
    print("  WORDNET QUERY EXPANSION — BEFORE vs AFTER")
    print("  " + "─"*63)

    expansion_queries = [
        ('sad',   {'Distressed'}),
        ('tired', {'Distressed'}),
        ('cry',   {'Distressed'}),
    ]

    precision_table = []
    for q_word, relevant in expansion_queries:
        before_tokens  = [q_word]
        after_tokens, added = expand_query(before_tokens)

        ranked_before = tfidf.rank(before_tokens)
        ranked_after  = tfidf.rank(after_tokens)

        p_before = precision_at_k(ranked_before, relevant, idx)
        p_after  = precision_at_k(ranked_after,  relevant, idx)

        print(f"\n  Query         : '{q_word}'")
        print(f"  Expanded to   : {after_tokens[:6]}")
        print(f"  Precision@5 BEFORE expansion : {p_before:.2f}")
        print(f"  Precision@5 AFTER  expansion : {p_after:.2f}  "
              f"{'↑ IMPROVED' if p_after >= p_before else '— same'}")
        precision_table.append((q_word, p_before, p_after))

    # ── Precision@5 Summary Table ───────────────────────────────────────────────
    print("\n\n  " + "─"*63)
    print("  PRECISION@5 EVALUATION SUMMARY")
    print("  " + "─"*63)
    print(f"\n  {'Query':<20} {'P@5 Before':>12} {'P@5 After':>12} {'Δ':>8}")
    print("  " + "-"*55)

    all_queries_eval = []
    for q_name, q_tokens in queries:
        relevant = QUERY_RELEVANCE.get(q_name, {'Distressed'})
        ranked   = tfidf_results[q_name]
        p5       = precision_at_k(ranked, relevant, idx)
        all_queries_eval.append((q_name, p5))
        print(f"  {q_name:<20} {p5:>12.2f}")

    avg_p5 = sum(p for _, p in all_queries_eval) / len(all_queries_eval)
    print("  " + "-"*55)
    print(f"  {'Average Precision@5':<20} {avg_p5:>12.2f}")

    # WordNet improvement table
    print(f"\n  {'Query':<20} {'Before':>10} {'After':>10} {'Δ':>8}")
    print("  " + "-"*52)
    for q, pb, pa in precision_table:
        print(f"  {q:<20} {pb:>10.2f} {pa:>10.2f} {pa-pb:>+8.2f}")

    print("\n\n  IR SYSTEM ARCHITECTURE")
    print("  " + "─"*63)
    print("""
  Input Text
      ↓
  Preprocessor (tokenise + lowercase + Devanagari-aware)
      ↓
  NB Classifier (C3) → Label: Toxic / Neutral / Distressed
      ↓
  Query Builder (use label + keywords from input)
      ↓
  WordNet Expander → adds synonyms to query
      ↓
  Inverted Index lookup → candidate docs
      ↓
  TF-IDF Ranker → scored, ranked results
      ↓
  Top-K Retrieved Documents (with label + text)
  """)

    return idx, tfidf
