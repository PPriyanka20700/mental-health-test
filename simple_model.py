"""
Minimal Depression/Stress Detection using only Python standard library
No external dependencies required
"""
import re
import math
import random
import pickle
from collections import Counter, defaultdict


class SimpleTextClassifier:
    def __init__(self):
        self.word_counts = {}
        self.class_counts = {}
        self.vocab = set()
        self.classes = set()
    
    def clean_text(self, text):
        """Simple text cleaning"""
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        words = text.split()
        return [w for w in words if len(w) > 2]
    
    def train(self, texts, labels):
        """Train using Naive Bayes"""
        print("Training Naive Bayes classifier...")
        
        for text, label in zip(texts, labels):
            words = self.clean_text(text)
            self.class_counts[label] = self.class_counts.get(label, 0) + 1
            self.classes.add(label)
            
            if label not in self.word_counts:
                self.word_counts[label] = {}
            
            for word in words:
                self.word_counts[label][word] = self.word_counts[label].get(word, 0) + 1
                self.vocab.add(word)
        
        self.total_docs = sum(self.class_counts.values())
        print(f"Trained on {self.total_docs} documents")
        print(f"Vocabulary size: {len(self.vocab)}")
        print(f"Classes: {list(self.classes)}")
    
    def predict(self, text):
        """Predict class for text"""
        words = self.clean_text(text)
        if not words:
            return None, 0.0, {}
        
        scores = {}
        for cls in self.classes:
            # Prior probability
            log_prob = math.log(self.class_counts[cls] / self.total_docs)
            
            # Likelihood
            for word in words:
                word_count = self.word_counts[cls].get(word, 0)
                total_words = sum(self.word_counts[cls].values())
                # Laplace smoothing
                prob = (word_count + 1) / (total_words + len(self.vocab))
                log_prob += math.log(prob)
            
            scores[cls] = log_prob
        
        # Convert to probabilities
        max_score = max(scores.values())
        exp_scores = {k: math.exp(v - max_score) for k, v in scores.items()}
        total = sum(exp_scores.values())
        probs = {k: v / total for k, v in exp_scores.items()}
        
        predicted_class = max(probs, key=probs.get)
        confidence = probs[predicted_class]
        
        return predicted_class, confidence, probs
    
    def save(self, path):
        """Save model"""
        with open(path, 'wb') as f:
            pickle.dump({
                'word_counts': self.word_counts,
                'class_counts': self.class_counts,
                'vocab': self.vocab,
                'classes': self.classes,
                'total_docs': self.total_docs
            }, f)
        print(f"Model saved to {path}")
    
    def load(self, path):
        """Load model"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.word_counts = data['word_counts']
            self.class_counts = data['class_counts']
            self.vocab = data['vocab']
            self.classes = data['classes']
            self.total_docs = data['total_docs']
        print(f"Model loaded from {path}")


def load_data(csv_path):
    """Load data from CSV"""
    texts = []
    labels = []
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        header = lines[0].strip().split(',')
        
        text_idx = header.index('text')
        label_idx = header.index('label')
        
        for line in lines[1:]:
            parts = line.strip().split(',')
            if len(parts) >= 2:
                texts.append(parts[text_idx])
                labels.append(parts[label_idx])
    
    return texts, labels


def split_data(texts, labels, test_ratio=0.2):
    """Split data into train and test"""
    combined = list(zip(texts, labels))
    random.shuffle(combined)
    
    split_idx = int(len(combined) * (1 - test_ratio))
    train = combined[:split_idx]
    test = combined[split_idx:]
    
    train_texts, train_labels = zip(*train)
    test_texts, test_labels = zip(*test)
    
    return list(train_texts), list(train_labels), list(test_texts), list(test_labels)


def main():
    print("=" * 50)
    print("Depression/Stress Detection (Minimal Version)")
    print("=" * 50)
    
    # Load data
    print("\nLoading data...")
    texts, labels = load_data("sample_data.csv")
    print(f"Loaded {len(texts)} samples")
    
    # Split data
    train_texts, train_labels, test_texts, test_labels = split_data(texts, labels)
    print(f"Train: {len(train_texts)}, Test: {len(test_texts)}")
    
    # Train model
    model = SimpleTextClassifier()
    model.train(train_texts, train_labels)
    
    # Save model
    model.save("simple_model.pkl")
    
    # Evaluate
    print("\nEvaluating...")
    correct = 0
    for text, true_label in zip(test_texts, test_labels):
        pred, conf, _ = model.predict(text)
        if pred == true_label:
            correct += 1
    
    accuracy = correct / len(test_labels)
    print(f"Test Accuracy: {accuracy:.2%}")
    
    # Interactive mode
    print("\n" + "=" * 50)
    print("Interactive Mode")
    print("=" * 50)
    print("Enter text to analyze (or 'quit' to exit):")
    
    while True:
        text = input("\n> ")
        if text.lower() in ['quit', 'exit', 'q']:
            break
        
        if not text.strip():
            continue
        
        pred, conf, probs = model.predict(text)
        
        print(f"\nPrediction: {pred}")
        print(f"Confidence: {conf:.2%}")
        print("Probabilities:")
        for cls, prob in probs.items():
            print(f"  {cls}: {prob:.2%}")


if __name__ == "__main__":
    main()
