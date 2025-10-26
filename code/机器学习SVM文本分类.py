import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

def read_file(filename):
    contents, labels = [], []
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                label, content = line.strip().split('\t')
                contents.append(content)
                labels.append(label)
            except:
                pass
    return contents, labels

def preprocess_and_vectorize(train_file, test_file):
    x_train, y_train = read_file(train_file)
    x_test, y_test = read_file(test_file)
    vectorizer = TfidfVectorizer(max_features=5000)
    x_train_tfidf = vectorizer.fit_transform(x_train)
    x_test_tfidf = vectorizer.transform(x_test)
    return x_train_tfidf, y_train, x_test_tfidf, y_test


def train_svm(x_train_tfidf, y_train):
    model = SVC(kernel='linear')
    model.fit(x_train_tfidf, y_train)
    return model


def evaluate_model(model, x_test_tfidf, y_test):
    y_pred = model.predict(x_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)
    print(f'准确率: {accuracy:.4f}')
    print('分类报告:')
    print(classification_report(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=model.classes_, yticklabels=model.classes_)
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title('混淆矩阵')
    plt.show()

if __name__ == "__main__":
    train_file = '../data/cnews.train.txt'
    test_file = '../data/cnews.test.txt'

    x_train_tfidf, y_train, x_test_tfidf, y_test = preprocess_and_vectorize(train_file, test_file)
    svm_model = train_svm(x_train_tfidf, y_train)
    evaluate_model(svm_model, x_test_tfidf, y_test)


