import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from sklearn.model_selection import train_test_split
from data_preprocessing import DataPreprocessor
from model import DepressionDetectionModel


def plot_confusion_matrix(y_true, y_pred, classes, save_path='confusion_matrix.png'):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Confusion matrix saved to {save_path}")
    plt.close()


def main():
    # Configuration
    CSV_PATH = "sample_data.csv"  # Using sample data for testing
    TEXT_COLUMN = "text"
    LABEL_COLUMN = "label"
    MODEL_PATH = "depression_detection_model.pkl"
    VECTORIZER_PATH = "vectorizer.pkl"
    PREPROCESSOR_PATH = "preprocessor.pkl"
    
    print("=" * 50)
    print("Depression/Stress Detection from Text")
    print("=" * 50)
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Load and prepare data
    print("\n[1/5] Loading and preparing data...")
    try:
        df = preprocessor.load_and_prepare_data(CSV_PATH, TEXT_COLUMN, LABEL_COLUMN)
    except FileNotFoundError:
        print(f"\nError: Dataset file not found at '{CSV_PATH}'")
        print("\nUsing sample_data.csv for testing...")
        return
    
    # Split data
    print("\n[2/5] Splitting data into train/validation/test sets...")
    X_train, X_test, y_train, y_test = preprocessor.prepare_train_test_split(df, test_size=0.2)
    
    # Further split training into train and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Validation set: {X_val.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Save preprocessor
    preprocessor.save_preprocessor(PREPROCESSOR_PATH)
    
    # Build model
    print("\n[3/5] Building ML model...")
    num_classes = len(preprocessor.label_encoder.classes_)
    model_builder = DepressionDetectionModel(num_classes)
    
    # Build TF-IDF vectorizer
    vectorizer = model_builder.build_tfidf_model(max_features=5000, ngram_range=(1, 2))
    
    # Choose model architecture
    print("\nAvailable models:")
    print("1. Random Forest")
    print("2. Logistic Regression")
    print("3. SVM")
    print("4. Naive Bayes")
    print("5. Gradient Boosting")
    
    model_choice = input("\nSelect model (1-5) [default: 1]: ").strip() or "1"
    
    if model_choice == "1":
        model_builder.build_random_forest(n_estimators=100, max_depth=10)
    elif model_choice == "2":
        model_builder.build_logistic_regression(C=1.0, max_iter=1000)
    elif model_choice == "3":
        model_builder.build_svm(C=1.0, kernel='rbf')
    elif model_choice == "4":
        model_builder.build_naive_bayes(alpha=1.0)
    elif model_choice == "5":
        model_builder.build_gradient_boosting(n_estimators=100, learning_rate=0.1)
    else:
        print("Invalid choice. Using Random Forest.")
        model_builder.build_random_forest()
    
    print(f"Selected model: {model_builder.model_type}")
    
    # Vectorize text data
    print("\n[4/5] Vectorizing text data...")
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf = vectorizer.transform(X_val)
    X_test_tfidf = vectorizer.transform(X_test)
    
    print(f"Training features shape: {X_train_tfidf.shape}")
    
    # Train model
    print("\nTraining model...")
    model_builder.train(X_train_tfidf, y_train)
    
    # Evaluate model
    print("\n[5/5] Evaluating model...")
    accuracy = model_builder.evaluate(X_test_tfidf, y_test)
    
    # Get predictions
    y_pred, confidence = model_builder.predict(X_test_tfidf)
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=preprocessor.label_encoder.classes_
    ))
    
    # Plot confusion matrix
    plot_confusion_matrix(
        y_test, y_pred,
        preprocessor.label_encoder.classes_
    )
    
    # Save model and vectorizer
    model_builder.save_model(MODEL_PATH, VECTORIZER_PATH)
    
    print("\n" + "=" * 50)
    print("Training completed successfully!")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Vectorizer saved to: {VECTORIZER_PATH}")
    print(f"Preprocessor saved to: {PREPROCESSOR_PATH}")
    print("=" * 50)


if __name__ == "__main__":
    main()
