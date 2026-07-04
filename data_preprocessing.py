import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

# Download NLTK resources
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')

class DataPreprocessor:
    def __init__(self):
        self.label_encoder = LabelEncoder()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
    
    def clean_text(self, text):
        """Clean and preprocess text data"""
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove user mentions and hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        tokens = [self.lemmatizer.lemmatize(word) for word in tokens 
                  if word not in self.stop_words and len(word) > 2]
        
        return ' '.join(tokens)
    
    def load_and_prepare_data(self, csv_path, text_column='text', label_column='label'):
        """Load and prepare the dataset"""
        print("Loading dataset...")
        df = pd.read_csv(csv_path)
        
        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        
        # Clean text
        print("Cleaning text data...")
        df['cleaned_text'] = df[text_column].apply(self.clean_text)
        
        # Remove empty texts
        df = df[df['cleaned_text'].str.len() > 0]
        
        # Encode labels
        df['encoded_label'] = self.label_encoder.fit_transform(df[label_column])
        
        print(f"Number of classes: {len(self.label_encoder.classes_)}")
        print(f"Classes: {self.label_encoder.classes_}")
        
        return df
    
    def prepare_train_test_split(self, df, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        X = df['cleaned_text'].values
        y = df['encoded_label'].values
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Training set size: {X_train.shape}")
        print(f"Test set size: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def save_preprocessor(self, path):
        """Save label encoder"""
        with open(path, 'wb') as f:
            pickle.dump({
                'label_encoder': self.label_encoder
            }, f)
        print(f"Preprocessor saved to {path}")
    
    def load_preprocessor(self, path):
        """Load label encoder"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.label_encoder = data['label_encoder']
        print(f"Preprocessor loaded from {path}")


if __name__ == "__main__":
    # Example usage
    preprocessor = DataPreprocessor()
    
    # Replace with your actual dataset path
    csv_path = "reddit_mental_health.csv"
    
    try:
        df = preprocessor.load_and_prepare_data(csv_path, text_column='text', label_column='label')
        X_train, X_test, y_train, y_test = preprocessor.prepare_train_test_split(df)
        preprocessor.save_preprocessor('preprocessor.pkl')
        
        print("\nData preprocessing completed successfully!")
        
    except FileNotFoundError:
        print(f"Dataset file not found at {csv_path}")
        print("Please download the Reddit Mental Health dataset from Kaggle and update the path.")
