# Support Ticket Classification & Prioritization System

Welcome to the **Support Ticket Classification System**. This machine learning pipeline is designed to help SaaS companies, internal IT operations, and customer support teams automatically triage incoming requests.

By automatically analyzing unstructured support tickets, this system drastically reduces the time teams spend manually sorting through the backlog, ensures critical issues are prioritized immediately, and ultimately improves customer satisfaction.

---

## 🎯 The Problem This Solves

In real-world companies, support teams receive hundreds or thousands of tickets daily. The biggest bottlenecks are:
1. **Misclassification**: Tickets are routed to the wrong department, causing delays.
2. **Hidden Urgencies**: Critical issues (like server outages) sit in the same queue as low-priority requests (like password resets).
3. **Wasted Resources**: Human agents waste valuable time reading and categorizing tickets instead of actually solving the customer's problem.

This system solves these issues by acting as an intelligent "first line of defense," reading the tickets and routing them instantly.

---

## ⚙️ How It Works

### 1. How Tickets Are Categorized
The categorization is powered by Natural Language Processing (NLP) and a Support Vector Machine (SVM) model. 
1. **Text Preprocessing**: When a raw ticket arrives, the text is cleaned. We remove punctuation, normalize case, and strip out "stop words" (common English words like "the", "and", "is" that carry no technical meaning) using the `NLTK` library.
2. **Feature Extraction**: The cleaned text is converted into numbers using **TF-IDF (Term Frequency-Inverse Document Frequency)**. This highlights unique, important keywords in the ticket (e.g., "router", "login", "broken") while down-weighting generic words.
3. **Machine Learning Model**: A **Linear Support Vector Classifier (LinearSVC)**—an algorithm highly effective at text classification—reads the TF-IDF numbers and maps the ticket into one of the known IT Categories (e.g., `Active Directory`, `Fileservice`, `Computer-Services`, `Software`).

### 2. How Priority Is Decided
While the ML model predicts the *Category*, the *Priority Level* (High, Medium, Low) is decided via a robust business-logic mapping system applied to the predicted category. 
- **High Priority**: Categories indicating business-blocking issues. If the model detects keywords mapping to `outage`, `security`, `critical`, or `network down`, the ticket is flagged as **High**.
- **Medium Priority**: Standard operational hurdles, such as software bugs, hardware requests, or access issues (`bug`, `error`, `software`).
- **Low Priority**: General queries, feature requests, or standard IT support questions (`Support general`).

*Note: In an enterprise setting, this logic can be easily expanded or swapped for a secondary ML model trained explicitly on priority historical data.*

---

## 📊 Evaluation Results & Insights

The model was trained on the open-source **Classification of IT Support Tickets** dataset (Zenodo) and evaluated against an unseen test set of 657 tickets.

**Overall Accuracy: 80%**

| Metric | Score | Insight |
|--------|-------|---------|
| **Accuracy** | 80% | The system correctly categorizes 8 out of 10 tickets instantly. |
| **Precision** | 80% | When the model predicts a category, it is highly reliable. |
| **Recall** | 74% | The model successfully finds and routes the vast majority of tickets belonging to specific classes. |

### Key Business Insights:
- **High Confidence on Distinct Issues**: The model achieved **95% F1-Score on Fileservice** requests and **100% on EOL (End of Life)** hardware tracking. This means these specific queues can be almost entirely automated with zero human misrouting.
- **Handling Ambiguity**: Categories like `Software` and `Support general` have overlap in the vocabulary used by users (e.g., "my software is generally broken"). By using class-balancing in the LinearSVC, we forced the model to pay closer attention to minority classes, boosting the `Software` routing accuracy from a poor 22% up to **59%**.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- Scikit-Learn, Pandas, NLTK

### Installation & Execution
Clone this repository and run the setup:

```bash
# Set up a virtual environment
python -m venv venv
# On Windows use: .\venv\Scripts\activate
# On Mac/Linux use: source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the training pipeline and evaluation
python main.py
```

### Interactive Notebook
For a step-by-step visual walkthrough of the data processing, model training, and confusion matrices, open the included Jupyter Notebook:
```bash
jupyter notebook ticket_classifier.ipynb
```

---

*This project was built to demonstrate operational ML in SaaS environments, proving that text classification isn't just about AI—it's about optimizing human workflows and accelerating time-to-resolution.*
