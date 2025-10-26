import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Embedding, Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from LSTM文本分类 import cat_to_id, word_to_id, test_dir, process_file, words, train_dir, val_dir

def TextCNN(vocab_size, embedding_dim=128, max_length=600, num_classes=10):
    model = models.Sequential()
    model.add(Embedding(input_dim=vocab_size + 1, output_dim=embedding_dim, input_length=max_length))
    model.add(Conv1D(filters=128, kernel_size=3, activation='relu'))
    model.add(MaxPooling1D(pool_size=2))

    model.add(Conv1D(filters=128, kernel_size=4, activation='relu'))
    model.add(MaxPooling1D(pool_size=2))

    model.add(Conv1D(filters=128, kernel_size=5, activation='relu'))
    model.add(MaxPooling1D(pool_size=2))

    model.add(Flatten())

    model.add(Dense(256, activation='relu'))
    model.add(Dropout(0.5))  # Dropout防止过拟合
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))

    model.add(Dense(num_classes, activation='softmax'))  # 使用softmax激活函数进行多分类

    return model

vocab_size = len(words)

x_train, y_train = process_file(train_dir, word_to_id, cat_to_id, max_length=600)
x_val, y_val = process_file(val_dir, word_to_id, cat_to_id, max_length=600)
x_test, y_test = process_file(test_dir, word_to_id, cat_to_id, max_length=600)

model = TextCNN(vocab_size=vocab_size)

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['categorical_accuracy'])

history = model.fit(x_train, y_train, epochs=20, batch_size=64, validation_data=(x_val, y_val))

test_loss, test_accuracy = model.evaluate(x_test, y_test)
print(f"Test Accuracy: {test_accuracy:.4f}")

import matplotlib.pyplot as plt


def plot_acc_loss(history):
    plt.subplot(121)
    plt.title('准确率趋势图')
    plt.plot(history.history['categorical_accuracy'], label='训练集', color='g')
    plt.plot(history.history['val_categorical_accuracy'], label='验证集', color='b', linestyle='-.')
    plt.xlabel('迭代次数')
    plt.ylabel('准确率')
    plt.legend()

    plt.subplot(122)
    plt.title('损失趋势图')
    plt.plot(history.history['loss'], label='训练集', color='g')
    plt.plot(history.history['val_loss'], label='验证集', color='b', linestyle='-.')
    plt.xlabel('迭代次数')
    plt.ylabel('损失')
    plt.legend()

    plt.tight_layout()
    plt.show()

plot_acc_loss(history)
model.save('../tmp/cnn_model.h5')
