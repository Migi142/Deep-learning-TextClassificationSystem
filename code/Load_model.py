import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

def load_vocab(vocab_path):
    with open(vocab_path, 'r', encoding='utf-8') as f:
        words = [line.strip() for line in f.readlines()]
    if '<UNK>' not in words:
        words.append('<UNK>')
    word_to_id = {word: idx for idx, word in enumerate(words)}
    return words, word_to_id

def text_to_sequence(text, word_to_id, max_length=600):
    words = list(text)
    sequence = [word_to_id.get(word, word_to_id.get('<UNK>')) for word in words]  # 使用get方法提供默认值
    return pad_sequences([sequence], maxlen=max_length)

model_path = '../tmp/my_model.h5'
model = load_model(model_path)

vocab_path = '../data/cnews.vocab.txt'
words, word_to_id = load_vocab(vocab_path)

input_text = "新游戏上线了，是真的好玩，大家的反响很热烈"

input_sequence = text_to_sequence(input_text, word_to_id)

prediction = model.predict(input_sequence)

predicted_class = np.argmax(prediction, axis=1)

def read_category():
    categories = ['体育', '财经', '房产', '家居', '教育', '科技', '时尚', '时政', '游戏', '娱乐']
    cat_to_id = dict(zip(categories, range(len(categories))))
    return categories, cat_to_id

categories, cat_to_id = read_category()
predicted_class_name = categories[predicted_class[0]]

print(f"输入文本 '{input_text}' 的分类结果是：{predicted_class_name}")