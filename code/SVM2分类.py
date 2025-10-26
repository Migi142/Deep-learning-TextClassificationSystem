import joblib
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score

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

    return x_train_tfidf, y_train, x_test_tfidf, y_test, vectorizer

def train_and_save_svm(x_train_tfidf, y_train, model_path, vectorizer_path):
    model = SVC(kernel='linear')
    model.fit(x_train_tfidf, y_train)
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    return model

if __name__ == "__main__":
    train_file = '../data/cnews.train.txt'
    test_file = '../data/cnews.test.txt'
    x_train_tfidf, y_train, x_test_tfidf, y_test, vectorizer = preprocess_and_vectorize(train_file, test_file)

    svm_model_path = '../tmp/svm_model.pkl'
    vectorizer_path = '../tmp/tfidf_vectorizer.pkl'
    svm_model = train_and_save_svm(x_train_tfidf, y_train, svm_model_path, vectorizer_path)
    y_pred = svm_model.predict(x_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"SVM模型准确率：{accuracy:.4f}")
