# Depression/Stress Detection from Text

An advanced NLP project that detects signs of depression or stress from social media posts or survey responses using deep learning models (LSTM, CNN-LSTM).

## Features

- **Multiple Model Architectures**: Bidirectional LSTM, CNN-LSTM Hybrid, and Deep LSTM
- **Text Preprocessing**: Advanced cleaning, tokenization, and lemmatization
- **Real-time Inference**: Interactive mode for single text predictions
- **Batch Processing**: Process multiple texts from a file
- **Visualization**: Training history plots and confusion matrices

## Dataset

This project uses the **Reddit Mental Health Dataset** from Kaggle:
- [Download Dataset](https://www.kaggle.com/datasets)
- Search for "Reddit Mental Health Dataset"
- Download and place the CSV file in the project directory

## Installation

1. Clone or download this project

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the Reddit Mental Health dataset from Kaggle and place it in the project directory as `reddit_mental_health.csv`

## Project Structure

```
.
�── data_preprocessing.py    # Data cleaning and preprocessing
├── model.py                # Model architectures (LSTM, CNN-LSTM)
├── train.py                # Training script
├── inference.py            # Inference script for predictions
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Usage

### 1. Train the Model

Run the training script:
```bash
python train.py
```

You will be prompted to select a model architecture:
- **Option 1**: Bidirectional LSTM (recommended)
- **Option 2**: CNN-LSTM Hybrid
- **Option 3**: Deep LSTM

The script will:
- Load and preprocess the dataset
- Split data into train/validation/test sets
- Train the selected model
- Save the model and preprocessor
- Generate training plots and confusion matrix

### 2. Make Predictions

#### Interactive Mode
Run the inference script for real-time predictions:
```bash
python inference.py
```

Enter text to analyze and get predictions with confidence scores.

#### Batch Processing
Process multiple texts from a file:
```bash
python inference.py --batch input.txt output.txt
```

## Model Architecture

### Bidirectional LSTM
- Embedding layer
- Bidirectional LSTM layers
- Dropout for regularization
- Dense output layer with softmax activation

### CNN-LSTM Hybrid
- Embedding layer
- 1D Convolutional layer
- Bidirectional LSTM
- Global max pooling
- Dense output layer

### Deep LSTM
- Multiple stacked bidirectional LSTM layers
- Dropout regularization
- Multiple dense layers
- Softmax output

## Performance Metrics

The model is evaluated using:
- Accuracy
- Precision, Recall, F1-score
- Confusion Matrix
- Training/Validation loss curves

## Example Output

```
Prediction: depression
Confidence: 87.45%

Class Probabilities:
  depression: 87.45%
  stress: 8.32%
  normal: 4.23%
```

## Customization

### Adjust Hyperparameters

Edit `train.py` to modify:
- `MAX_WORDS`: Vocabulary size (default: 10000)
- `MAX_LEN`: Maximum sequence length (default: 200)
- `EMBEDDING_DIM`: Embedding dimension (default: 128)
- `EPOCHS`: Training epochs (default: 20)
- `BATCH_SIZE`: Batch size (default: 32)

### Dataset Configuration

Update these variables in `train.py` to match your dataset:
- `CSV_PATH`: Path to your dataset
- `TEXT_COLUMN`: Name of the text column
- `LABEL_COLUMN`: Name of the label column

## Requirements

- Python 3.8+
- TensorFlow 2.15.0
- PyTorch 2.1.0
- Transformers 4.35.0
- Pandas, NumPy, Scikit-learn
- NLTK

## Notes

- The model is trained on Reddit mental health posts and may not generalize to all contexts
- This is a research/educational project and should not be used for clinical diagnosis
- Always consult mental health professionals for actual diagnosis and treatment

## Future Improvements

- Implement BERT-based models for better performance
- Add data augmentation techniques
- Include explainability features (attention visualization)
- Deploy as a web application
- Add multi-language support

## License

This project is for educational purposes. Please ensure you have the right to use the dataset and comply with its terms of use.
