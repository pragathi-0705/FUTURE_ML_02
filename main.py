import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

# Download NLTK stopwords
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

def clean_text(text):
    """Clean the support ticket text."""
    if pd.isna(text):
        return ""
    # Lowercase
    text = str(text).lower()
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    # Remove stopwords
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

def assign_priority(category):
    """
    Map categories to priority levels.
    In a real system, you might have explicit priority labels. 
    Here we use a business-logic mapping based on standard IT categories.
    """
    category = str(category).lower().strip()
    
    # Priority mapping logic based on typical IT categories
    high_priority = ['outage', 'security', 'critical', 'network', 'system down']
    medium_priority = ['bug', 'error', 'technical issue', 'hardware', 'software']
    
    for hp in high_priority:
        if hp in category:
            return 'High'
            
    for mp in medium_priority:
        if mp in category:
            return 'Medium'
            
    return 'Low'

def load_data():
    """Load train and test data."""
    # Assuming the structure is single column text and category respectively
    X_train_df = pd.read_csv('data/X_train.csv')
    X_test_df = pd.read_csv('data/X_test.csv')
    y_train_df = pd.read_csv('data/y_train.csv')
    y_test_df = pd.read_csv('data/y_test.csv')
    
    print("Columns in X_train:", X_train_df.columns.tolist())
    print("Columns in y_train:", y_train_df.columns.tolist())
    
    # Extract the first column which usually contains the text/labels
    # The zenodo dataset usually has a 'text' column for X and 'label' for y
    x_col = 'text'
    y_col = 'category_truth'
    
    X_train = X_train_df[x_col].apply(clean_text)
    X_test = X_test_df[x_col].apply(clean_text)
    
    y_train = y_train_df[y_col]
    y_test = y_test_df[y_col]
    
    return X_train, X_test, y_train, y_test

def main():
    print("Loading data...")
    try:
        X_train, X_test, y_train, y_test = load_data()
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    
    print("\nTraining TF-IDF + LinearSVC Pipeline...")
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True)),
        ('clf', LinearSVC(class_weight='balanced', random_state=42))
    ])
    
    pipeline.fit(X_train, y_train)
    
    print("\nEvaluating Model...")
    y_pred = pipeline.predict(X_test)
    
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    print("\nSample Predictions with Priority:")
    # Show a few predictions and their assigned priority
    sample_indices = np.random.choice(len(X_test), 5, replace=False)
    for idx in sample_indices:
        text = X_test.iloc[idx]
        actual = y_test.iloc[idx]
        predicted = y_pred[idx]
        priority = assign_priority(predicted)
        
        print("-" * 50)
        # Showing first 100 chars of cleaned text
        print(f"Text (Cleaned snippet): {text[:100]}...") 
        print(f"Actual Category: {actual}")
        print(f"Predicted Category: {predicted}")
        print(f"Assigned Priority: {priority}")

if __name__ == "__main__":
    main()
