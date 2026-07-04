import numpy as np
import pickle
from data_preprocessing import DataPreprocessor


class DepressionDetector:
    def __init__(self, model_path, vectorizer_path, preprocessor_path):
        """Initialize the detector with trained model and preprocessor"""
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        
        with open(vectorizer_path, 'rb') as f:
            self.vectorizer = pickle.load(f)
        
        with open(preprocessor_path, 'rb') as f:
            data = pickle.load(f)
            self.label_encoder = data['label_encoder']
        
        # Initialize preprocessor for text cleaning
        self.preprocessor = DataPreprocessor()
        self.preprocessor.label_encoder = self.label_encoder
        
        print(f"Model loaded from {model_path}")
        print(f"Vectorizer loaded from {vectorizer_path}")
        print(f"Preprocessor loaded from {preprocessor_path}")
        print(f"Classes: {self.label_encoder.classes_}")
    
    def predict_single(self, text):
        """Predict depression/stress level for a single text"""
        # Clean the text
        cleaned_text = self.preprocessor.clean_text(text)
        
        if not cleaned_text:
            return None
        
        # Vectorize the text
        text_tfidf = self.vectorizer.transform([cleaned_text])
        
        # Make prediction
        predicted_class = self.model.predict(text_tfidf)[0]
        
        # Get confidence if available
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(text_tfidf)[0]
            confidence = np.max(probabilities)
            class_probabilities = {
                self.label_encoder.inverse_transform([i])[0]: float(prob)
                for i, prob in enumerate(probabilities)
            }
        else:
            confidence = 1.0
            class_probabilities = {self.label_encoder.inverse_transform([predicted_class])[0]: 1.0}
        
        class_label = self.label_encoder.inverse_transform([predicted_class])[0]
        
        return {
            'predicted_class': class_label,
            'confidence': float(confidence),
            'probabilities': class_probabilities,
            'cleaned_text': cleaned_text
        }
    
    def predict_batch(self, texts):
        """Predict depression/stress level for multiple texts"""
        results = []
        for text in texts:
            result = self.predict_single(text)
            results.append(result)
        return results


def interactive_mode():
    """Interactive mode for real-time predictions"""
    MODEL_PATH = "depression_detection_model.pkl"
    VECTORIZER_PATH = "vectorizer.pkl"
    PREPROCESSOR_PATH = "preprocessor.pkl"
    
    print("=" * 50)
    print("Depression/Stress Detection - Interactive Mode")
    print("=" * 50)
    
    try:
        detector = DepressionDetector(MODEL_PATH, VECTORIZER_PATH, PREPROCESSOR_PATH)
    except Exception as e:
        print(f"\nError loading model: {e}")
        print("\nPlease ensure:")
        print("1. The model file exists: depression_detection_model.pkl")
        print("2. The vectorizer file exists: vectorizer.pkl")
        print("3. The preprocessor file exists: preprocessor.pkl")
        print("4. You have trained the model using train.py")
        return
    
    print("\nEnter text to analyze (or 'quit' to exit):")
    print("-" * 50)
    
    while True:
        text = input("\n> ")
        
        if text.lower() in ['quit', 'exit', 'q']:
            print("\nExiting...")
            break
        
        if not text.strip():
            continue
        
        result = detector.predict_single(text)
        
        if result is None:
            print("Error: Text is too short after cleaning.")
            continue
        
        print(f"\nPrediction: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print("\nClass Probabilities:")
        for class_name, prob in result['probabilities'].items():
            print(f"  {class_name}: {prob:.2%}")


def batch_prediction(input_file, output_file):
    """Predict on a batch of texts from a file"""
    MODEL_PATH = "depression_detection_model.pkl"
    VECTORIZER_PATH = "vectorizer.pkl"
    PREPROCESSOR_PATH = "preprocessor.pkl"
    
    print(f"Loading model...")
    detector = DepressionDetector(MODEL_PATH, VECTORIZER_PATH, PREPROCESSOR_PATH)
    
    print(f"Reading texts from {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        texts = [line.strip() for line in f if line.strip()]
    
    print(f"Processing {len(texts)} texts...")
    results = detector.predict_batch(texts)
    
    print(f"Saving results to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        for text, result in zip(texts, results):
            f.write(f"Text: {text}\n")
            f.write(f"Prediction: {result['predicted_class']}\n")
            f.write(f"Confidence: {result['confidence']:.2%}\n")
            f.write("-" * 50 + "\n")
    
    print(f"Batch prediction completed!")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "--batch":
            if len(sys.argv) < 4:
                print("Usage: python inference.py --batch <input_file> <output_file>")
            else:
                batch_prediction(sys.argv[2], sys.argv[3])
        else:
            print("Usage: python inference.py [--batch <input_file> <output_file>]")
    else:
        interactive_mode()
