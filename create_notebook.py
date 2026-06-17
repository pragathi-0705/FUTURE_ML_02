import nbformat as nbf

nb = nbf.v4.new_notebook()

# Cell 1
text_markdown = """\
# Support Ticket Classification System

This notebook demonstrates an end-to-end Machine Learning system to automatically classify customer support tickets into categories and assign priority levels.

**Objective:**
- Read customer support tickets (text)
- Automatically classify them into categories
- Assign a priority level (High / Medium / Low)

This acts as a decision-support system to help businesses respond faster and reduce backlog.
"""
nb.cells.append(nbf.v4.new_markdown_cell(text_markdown))

# Cell 2
code_1 = """\
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Download NLTK stopwords
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))
"""
nb.cells.append(nbf.v4.new_code_cell(code_1))

# Cell 3
code_2 = """\
def clean_text(text):
    \"\"\"Clean the support ticket text.\"\"\"
    if pd.isna(text):
        return ""
    # Lowercase
    text = str(text).lower()
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\\s]', '', text)
    # Remove extra spaces
    text = re.sub(r'\\s+', ' ', text).strip()
    # Remove stopwords
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

def assign_priority(category):
    \"\"\"
    Map categories to priority levels.
    Here we use a business-logic mapping based on standard IT categories.
    \"\"\"
    category = str(category).lower().strip()
    
    high_priority = ['outage', 'security', 'critical', 'network', 'system down']
    medium_priority = ['bug', 'error', 'technical issue', 'hardware', 'software', 'access', 'password']
    
    for hp in high_priority:
        if hp in category:
            return 'High'
            
    for mp in medium_priority:
        if mp in category:
            return 'Medium'
            
    return 'Low'
"""
nb.cells.append(nbf.v4.new_code_cell(code_2))

# Cell 4
code_3 = """\
# Load data
X_train_df = pd.read_csv('data/X_train.csv')
X_test_df = pd.read_csv('data/X_test.csv')
y_train_df = pd.read_csv('data/y_train.csv')
y_test_df = pd.read_csv('data/y_test.csv')

x_col = 'text'
y_col = 'category_truth'

print("Preprocessing Text Data...")
X_train = X_train_df[x_col].apply(clean_text)
X_test = X_test_df[x_col].apply(clean_text)

y_train = y_train_df[y_col]
y_test = y_test_df[y_col]

print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
"""
nb.cells.append(nbf.v4.new_code_cell(code_3))

# Cell 5
code_4 = """\
# Build and train Pipeline
print("Training TF-IDF + LinearSVC Pipeline...")
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True)),
    ('clf', LinearSVC(class_weight='balanced', random_state=42))
])

pipeline.fit(X_train, y_train)
"""
nb.cells.append(nbf.v4.new_code_cell(code_4))

# Cell 6
code_5 = """\
# Evaluate Model
print("Evaluating Model...")
y_pred = pipeline.predict(X_test)

print("Classification Report:")
print(classification_report(y_test, y_pred))
"""
nb.cells.append(nbf.v4.new_code_cell(code_5))

# Cell 7
code_6 = """\
# Confusion Matrix Visualization
cm = confusion_matrix(y_test, y_pred)
labels = sorted(y_test.unique())

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()
"""
nb.cells.append(nbf.v4.new_code_cell(code_6))

# Cell 8
code_7 = """\
# Sample Predictions with Priority Assignment
print("Sample Predictions with Priority:")
sample_indices = np.random.choice(len(X_test), 5, replace=False)

for idx in sample_indices:
    original_text = X_test_df.iloc[idx][x_col]
    cleaned_text = X_test.iloc[idx]
    actual = y_test.iloc[idx]
    predicted = y_pred[idx]
    priority = assign_priority(predicted)
    
    print("-" * 60)
    print(f"Original Text snippet: {original_text[:150]}...")
    print(f"Cleaned Text snippet: {cleaned_text[:150]}...")
    print(f"Actual Category: {actual}")
    print(f"Predicted Category: {predicted}")
    print(f"Assigned Priority: [{priority}]")
"""
nb.cells.append(nbf.v4.new_code_cell(code_7))

nbf.write(nb, 'ticket_classifier.ipynb')
