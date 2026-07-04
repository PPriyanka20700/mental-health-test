from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import GridSearchCV
import numpy as np
import pickle


class DepressionDetectionModel:
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.model = None
        self.vectorizer = None
        self.model_type = None
    
    def build_tfidf_model(self, max_features=5000, ngram_range=(1, 2)):
        """Build TF-IDF vectorizer"""
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
        return self.vectorizer
    
    def build_random_forest(self, n_estimators=100, max_depth=10):
        """Build Random Forest classifier"""
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1
        )
        self.model_type = 'random_forest'
        return self.model
    
    def build_logistic_regression(self, C=1.0, max_iter=1000):
        """Build Logistic Regression classifier"""
        self.model = LogisticRegression(
            C=C,
            max_iter=max_iter,
            random_state=42,
            n_jobs=-1
        )
        self.model_type = 'logistic_regression'
        return self.model
    
    def build_svm(self, C=1.0, kernel='rbf'):
        """Build SVM classifier"""
        self.model = SVC(
            C=C,
            kernel=kernel,
            probability=True,
            random_state=42
        )
        self.model_type = 'svm'
        return self.model
    
    def build_naive_bayes(self, alpha=1.0):
        """Build Naive Bayes classifier"""
        self.model = MultinomialNB(alpha=alpha)
        self.model_type = 'naive_bayes'
        return self.model
    
    def build_gradient_boosting(self, n_estimators=100, learning_rate=0.1):
        """Build Gradient Boosting classifier"""
        self.model = GradientBoostingClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            random_state=42
        )
        self.model_type = 'gradient_boosting'
        return self.model
    
    def train(self, X_train, y_train):
        """Train the model"""
        print(f"Training {self.model_type} model...")
        self.model.fit(X_train, y_train)
        print("Training completed!")
    
    def evaluate(self, X_test, y_test):
        """Evaluate the model"""
        accuracy = self.model.score(X_test, y_test)
        print(f"\nTest Accuracy: {accuracy:.4f}")
        return accuracy
    
    def predict(self, X):
        """Make predictions"""
        predicted_classes = self.model.predict(X)
        
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(X)
            confidence_scores = np.max(probabilities, axis=1)
        else:
            confidence_scores = np.ones(len(predicted_classes))
        
        return predicted_classes, confidence_scores
    
    def save_model(self, model_path, vectorizer_path):
        """Save the model and vectorizer"""
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        print(f"Model saved to {model_path}")
        print(f"Vectorizer saved to {vectorizer_path}")
    
    def load_model(self, model_path, vectorizer_path):
        """Load a saved model and vectorizer"""
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        with open(vectorizer_path, 'rb') as f:
            self.vectorizer = pickle.load(f)
        print(f"Model loaded from {model_path}")
        print(f"Vectorizer loaded from {vectorizer_path}")


if __name__ == "__main__":
    # Example usage
    num_classes = 3
    
    model_builder = DepressionDetectionModel(num_classes)
    
    print("Building TF-IDF Vectorizer:")
    vectorizer = model_builder.build_tfidf_model()
    
    print("\nBuilding Random Forest Model:")
    model = model_builder.build_random_forest()
    print(model)
