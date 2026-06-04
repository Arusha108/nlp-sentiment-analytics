# 🧠 Intelligent Document Sentiment & Analytics Engine

A production-grade, end-to-end Natural Language Processing (NLP) architecture engineered to classify unstructured text data and isolate underlying macro-themes automatically via unsupervised machine learning clustering.

---

## 🛠️ System Architecture & Workflow

The pipeline utilizes a dual-model engineering topology to process raw text fields through sequential stages:

1. **Linguistic Sanitization Pipeline (`src/text_processor.py`):** Employs **spaCy lemmatization** protocols and customized regex filters to strip HTML tags, numbers, punctuation, system artifacts, and standard stop words.
2. **Supervised Sentiment Classifier Branch (`src/model.py`):** Vectorizes clean text tokens into structural numerical matrices using **TF-IDF Vectorization** and applies an optimized **Logistic Regression model** for high-fidelity positive/negative sentiment categorization.
3. **Unsupervised Topic Modeling Matrix (`src/model.py`):** Utilizes **Latent Dirichlet Allocation (LDA)** to iterate over unlabelled document strings and isolate hidden categorical keyword clusters automatically.

---

## 🚀 How to Run and Use This Project Locally

Follow this step-by-step terminal execution sequence to clone the repository architecture and boot the application dashboard on your local machine.

### 1. Clone the Project Workspace
Open your local code terminal, navigate to your target directory (e.g., Desktop), and download the repository:
```bash
git clone [https://github.com/Arusha108/nlp-sentiment-analytics.git](https://github.com/Arusha108/nlp-sentiment-analytics.git)
cd nlp-sentiment-analytics