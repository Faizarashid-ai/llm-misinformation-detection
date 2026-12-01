# LLM-Generated Misinformation Detection

<a href="https://faizarashid-ai.github.io/llm-misinformation-detection/"><img src="assets/page_preview.png" alt="Preview of the interactive project page. Click to open it." width="100%"></a>

**[Open the interactive project page](https://faizarashid-ai.github.io/llm-misinformation-detection/)** with the 3D results chart and a step-by-step view of how it works.


Two experiments on detecting misinformation and fake news: retrieval-augmented claim verification on FEVER, and ASR-MRAG, a hybrid fake news detector that combines a classical classifier with FAISS-based evidence retrieval.

## Contents

| File | What it does |
|---|---|
| `fever_baselines.ipynb` | Zero-shot vs. evidence-based claim verification on FEVER with BART-large-MNLI |
| `asr_mrag_fake_news.ipynb` | ASR-MRAG hybrid detector vs. a TF-IDF + Logistic Regression baseline on 44,898 news articles |

Both notebooks run on Google Colab. No API keys are needed.

## 1. FEVER Claim Verification Baselines

**Task:** label each claim as SUPPORTS, REFUTES or NOT ENOUGH INFO

**Data:** [copenlu/fever_gold_evidence](https://huggingface.co/datasets/copenlu/fever_gold_evidence), validation split

**Model:** [facebook/bart-large-mnli](https://huggingface.co/facebook/bart-large-mnli)

**Evaluation:** 200 unique claims from the validation split (64 SUPPORTS, 68 REFUTES, 68 NOT ENOUGH INFO)

| Baseline | Input | Accuracy | Macro F1 |
|---|---|---|---|
| Zero-shot | Claim only | 37.0% | 0.272 |
| Evidence-based NLI (retrieval-augmented) | Claim + gold evidence sentences | 68.0% | 0.673 |

Without evidence, the model predicts SUPPORTS for almost every claim, which is close to chance on three balanced classes. Checking the claim against evidence with natural language inference (evidence as premise, claim as hypothesis) almost doubles accuracy, which shows how much fact verification depends on retrieved evidence. NOT ENOUGH INFO remains the hardest class (F1 0.50).

## 2. ASR-MRAG: Hybrid Fake News Detection

**Data:** [mrm8488/fake-news](https://huggingface.co/datasets/mrm8488/fake-news), 44,898 articles, 80/20 stratified split

**Pipeline:**
1. A TF-IDF (1-2 grams) + Logistic Regression classifier predicts REAL or FAKE
2. The main claim of the article is extracted (longest of the first five sentences)
3. Sentence-BERT (all-MiniLM-L6-v2) embeds the claim, and FAISS retrieves the most similar training articles
4. A retrieval prediction is made from claim-evidence cosine similarity and word overlap
5. When the two predictions disagree, the retrieval prediction is used only if similarity is high (> 0.75)

**Results on the full test set:**

| Method | Accuracy | F1 (Fake) |
|---|---|---|
| TF-IDF + Logistic Regression | 0.9883 | 0.9888 |
| ASR-MRAG (Hybrid) | 0.8700 | 0.8596 |

**Discussion:** the TF-IDF baseline is very strong on this dataset, which shows that real and fake articles differ strongly in vocabulary and style. ASR-MRAG trades accuracy for evidence-based decisions: each prediction can be traced to retrieved similar articles, which makes it more explainable. The hand-set similarity thresholds are the main source of errors, and learning them (for example with a small classifier on top of the retrieval features) is the clearest next step.

## Setup

```bash
pip install datasets transformers sentence-transformers faiss-cpu scikit-learn pandas matplotlib tqdm
```

Or open each notebook in Google Colab and run all cells.
