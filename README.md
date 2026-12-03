
# Context-Aware Toxic Comment Detection

## Project Overview

This project focuses on detecting toxic and non-toxic comments using Natural Language Processing (NLP), Machine Learning, Deep Learning, and Transformer-based models.

The main objective is to identify harmful language in online conversations while understanding the context and meaning of complete sentences rather than relying only on offensive keywords.

## Project Phases

### Phase 1 – Machine Learning and Deep Learning

- Dataset collection and preprocessing
- Exploratory Data Analysis (EDA)
- Text cleaning and normalization
- Tokenization and TF-IDF Vectorization
- Logistic Regression
- Artificial Neural Network (ANN)
- Convolutional Neural Network (CNN)
- Bidirectional LSTM (BiLSTM)
- BiLSTM with Attention Mechanism
- Model evaluation and comparison

### Phase 2 – Transformer-Based Learning

- DistilBERT model implementation
- Frozen DistilBERT training
- Fine-tuning pretrained DistilBERT
- Learning rate experiments
- Classification threshold tuning
- Model performance comparison
- Contextual error analysis
- Final test-set evaluation

## Dataset

**Google Civil Comments Dataset**

- Text column: `text`
- Original target: `toxicity`
- Binary target: `label`
- Toxic: 1
- Non-Toxic: 0

A toxicity threshold of 0.5 is used to convert continuous toxicity scores into binary labels.

## Technologies Used

- Python
- NLP
- Pandas and NumPy
- Scikit-learn
- TensorFlow and Keras
- PyTorch
- Hugging Face Transformers
- DistilBERT
- Matplotlib and Seaborn
- Jupyter Notebook

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC
- PR-AUC
- False Positive Rate (FPR)

## Project Objectives

1. Identify toxic and non-toxic online comments.
2. Compare traditional machine learning and deep learning approaches.
3. Understand the importance of contextual information in text classification.
4. Explore attention mechanisms and transformer-based models.
5. Reduce false predictions through threshold tuning and error analysis.

## Expected Outcome

Develop a context-aware toxic comment classification system that identifies harmful online language and evaluates different machine learning, deep learning, and transformer-based approaches.

## Conclusion

This project explores the progression of toxic comment detection from traditional machine learning models to advanced transformer-based architectures. It highlights the importance of context, attention mechanisms, and transfer learning in building more effective text classification systems.

