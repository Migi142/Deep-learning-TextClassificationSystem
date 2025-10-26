import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

class ModelLoader:
    @staticmethod
    def load_cnn():
        return load_model('../tmp/cnn_model.h5')
    @staticmethod
    def load_rnn():
        return load_model('../tmp/rnn_model.h5')
    @staticmethod
    def load_lstm():
        return load_model('../tmp/my_model.h5')

class TextProcessor:
    def __init__(self):
        self.word_to_id = self.load_vocab('../data/cnews.vocab.txt')[1]
        self.categories, _ = self.read_category()
    @staticmethod
    def load_vocab(vocab_path):
        with open(vocab_path, 'r', encoding='utf-8') as f:
            words = [line.strip() for line in f.readlines()]
        if '<UNK>' not in words:
            words.append('<UNK>')
        return words, {word: idx for idx, word in enumerate(words)}
    @staticmethod
    def read_category():
        categories = ['体育', '财经', '房产', '家居', '教育', '科技', '时尚', '时政', '游戏', '娱乐']
        return categories, dict(zip(categories, range(len(categories))))

class ClassificationApp:
    def __init__(self, root):
        self.root = root
        self.root.title("多模型文本分类器")
        self.root.geometry("850x650")
        self.text_processor = TextProcessor()
        self.current_model = None
        self.current_vectorizer = None
        self.model_type = "LSTM"
        self.create_widgets()
        self.load_selected_model()

    def create_widgets(self):
        model_frame = tk.Frame(self.root, relief=tk.GROOVE, bd=2)
        model_frame.pack(pady=15, padx=20, fill=tk.X)
        ttk.Label(model_frame, text="选择模型:", font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
        self.model_selector = ttk.Combobox(
            model_frame,
            values=["CNN", "RNN", "LSTM"],
            state="readonly",
            width=8,
            font=('Arial', 10)
        )
        self.model_selector.set("LSTM")
        self.model_selector.pack(side=tk.LEFT, padx=5)
        self.model_selector.bind("<<ComboboxSelected>>", self.on_model_change)
        self.model_status = tk.Label(
            model_frame,
            text="当前模型：LST [已加载]",
            fg="#4CAF50",
            font=('Arial', 9, 'italic')
        )
        self.model_status.pack(side=tk.RIGHT, padx=10)
        input_frame = tk.Frame(self.root)
        input_frame.pack(pady=15, fill=tk.X, padx=20)

        ttk.Label(input_frame, text="输入文本:", font=('Arial', 11)).pack(side=tk.LEFT)
        self.entry = ttk.Entry(input_frame, width=70, font=('Arial', 11))
        self.entry.pack(side=tk.LEFT, padx=10)
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=10)

        self.predict_btn = ttk.Button(
            btn_frame,
            text="执行分类",
            command=self.predict,
            style="Accent.TButton"
        )
        self.predict_btn.pack(side=tk.LEFT, padx=5)
        result_frame = tk.Frame(self.root, relief=tk.GROOVE, bd=2)
        result_frame.pack(pady=20, padx=20, fill=tk.BOTH, expand=True)

        self.result_text = tk.Text(
            result_frame,
            wrap=tk.WORD,
            font=('Arial', 11),
            padx=10,
            pady=10
        )
        self.result_text.pack(fill=tk.BOTH, expand=True)
        self.status_bar = tk.Label(
            self.root,
            text="就绪",
            bd=1,
            relief=tk.SUNKEN,
            anchor=tk.W,
            font=('Arial', 9)
        )
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def on_model_change(self, event):
        self.model_type = self.model_selector.get()
        self.load_selected_model()

    def load_selected_model(self):
        try:
            if self.model_type == "SVM":
                self.current_model, self.current_vectorizer = ModelLoader.load_svm()
            else:
                self.current_model = {
                    "CNN": ModelLoader.load_cnn,
                    "RNN": ModelLoader.load_rnn,
                    "LSTM": ModelLoader.load_lstm
                }[self.model_type]()

            self.model_status.config(
                text=f"当前模型：{self.model_type} [已加载]",
                fg="#4CAF50"
            )
            self.status_bar.config(text=f"{self.model_type}模型加载成功")
        except Exception as e:
            self.model_status.config(
                text=f"模型加载失败：{str(e)}",
                fg="#FF0000"
            )
            messagebox.showerror("错误", f"模型加载失败：{str(e)}")

    def predict(self):
        text = self.entry.get().strip()
        if not text:
            messagebox.showwarning("警告", "请输入待分类文本")
            return

        try:
            self.status_bar.config(text="预测中...")
            self.result_text.delete(1.0, tk.END)

            if self.model_type == "SVM":
                print("SVM")

            else:
                sequence = pad_sequences(
                    [[self.text_processor.word_to_id.get(c, self.text_processor.word_to_id['<UNK>']) for c in text]],
                    maxlen=600
                )
                prediction = self.current_model.predict(sequence, verbose=0)[0]
                proba = prediction
                prediction = np.argmax(prediction)
            result_str = f"〖{self.model_type}模型预测结果〗\n\n"
            result_str += f"分类结论：{self.text_processor.categories[prediction]}\n\n"
            result_str += "详细概率分布：\n"
            for cat, score in zip(self.text_processor.categories, proba):
                result_str += f"• {cat}: {score * 100:.2f}%\n" if self.model_type != "SVM" \
                    else f"• {cat}: {score:.3f}\n"
            self.result_text.insert(tk.END, result_str)
            self.status_bar.config(text="预测完成")
        except Exception as e:
            self.status_bar.config(text="预测出错")
            messagebox.showerror("错误", f"预测失败：{str(e)}")


if __name__ == "__main__":
    root = tk.Tk()
    style = ttk.Style()
    style.theme_use('clam')
    style.configure('Accent.TButton', foreground='white', background='#4CAF50')
    app = ClassificationApp(root)
    root.mainloop()