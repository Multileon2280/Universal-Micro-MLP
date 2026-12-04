import html
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request

# Автопоиск папки с mlp_ai_v4.py (для Pydroid 3)
for root, dirs, files in os.walk("/storage/emulated/0"):
    if "mlp_ai_v4.py" in files:
        sys.path.insert(0, root)
        os.chdir(root)
        break

from mlp_ai_v4 import UniversalMLP


class CharEncoder:
    def __init__(self, text=""):
        if text:
            self.chars = sorted(list(set(text)))
        else:
            base_chars = (
                "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
                "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
                "0123456789 .,!?;:-()\"'\n"
            )
            self.chars = sorted(list(set(base_chars)))

        self.char_to_int = {ch: i for i, ch in enumerate(self.chars)}
        self.int_to_char = {i: ch for i, ch in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

    def encode_sequence(self, seq):
        vec = []
        v_size = self.vocab_size
        for ch in seq:
            idx = self.char_to_int.get(ch, 0)
            one_hot = [0.0] * v_size
            one_hot[idx] = 1.0
            vec.extend(one_hot)
        return vec


class TextBrain:
    def __init__(self, seq_length=5):
        self.seq_length = seq_length
        self.encoder = None
        self.ai = None

    def download_text(self, url):
        print("Скачиваю статью...")
        try:
            safe_url = urllib.parse.quote(url, safe=":/?#[]@!$&'()*+,;=")
            req = urllib.request.Request(
                safe_url, headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(req, timeout=10) as response:
                raw_html = response.read().decode("utf-8", errors="ignore")

            paragraphs = re.findall(r"<p[^>]*>(.*?)</p>", raw_html, flags=re.DOTALL)
            clean_parts = []
            for p in paragraphs:
                p_text = re.sub(r"<[^>]+>", "", p)
                p_text = re.sub(r"\[\d+\]", "", p_text)
                p_text = html.unescape(p_text)
                p_text = re.sub(r"\s+", " ", p_text).strip()
                if len(p_text) > 40:
                    clean_parts.append(p_text)

            return " ".join(clean_parts)
        except Exception as e:
            print(f"Ошибка загрузки: {e}")
            return ""
    def train(self, text, epochs=12, max_len=450):
        text = text[:max_len]
        self.encoder = CharEncoder(text)
        vocab = self.encoder.vocab_size
        in_size = self.seq_length * vocab

        print(f"Словарь: {vocab} символов. Сеть: {in_size} -> 32 -> {vocab}")
        self.ai = UniversalMLP(
            layers=[in_size, 32, vocab],
            activation="relu",
            lr=0.02,
            dropout=0.05,
        )

        X, y = [], []
        for i in range(len(text) - self.seq_length):
            seq_in = text[i : i + self.seq_length]
            char_out = text[i + self.seq_length]

            X.append(self.encoder.encode_sequence(seq_in))
            out_idx = self.encoder.char_to_int[char_out]
            y.append(UniversalMLP.one_hot(out_idx, vocab))

        print(f"Обучаю на {len(X)} примерах ({epochs} эпох)...")
        t0 = time.time()
        self.ai.fit(X, y, epochs=epochs, verbose=True)
        print(f"Готово за {time.time() - t0:.1f} сек!")
        self.ai.save("text_brain.json")

    def _sample_with_temperature(self, logits, temperature=0.5):
        scaled = [v / max(0.1, temperature) for v in logits]
        probs = UniversalMLP.softmax(scaled)
        r = random.random()
        cumulative = 0.0
        for idx, p in enumerate(probs):
            cumulative += p
            if r <= cumulative:
                return idx
        return len(probs) - 1

    def generate(self, start_text, length=100, temperature=0.4):
        if not self.ai or not self.encoder:
            raise RuntimeError("Модель еще не обучена!")

        filtered = "".join(
            ch if ch in self.encoder.char_to_int else " " for ch in start_text
        )
        current_seq = filtered[-self.seq_length :].rjust(self.seq_length)
        generated = list(current_seq)

        for _ in range(length):
            x_vec = self.encoder.encode_sequence(current_seq)
            logits = self.ai.forward(x_vec, training=False)[-1]
            next_idx = self._sample_with_temperature(logits, temperature)
            next_char = self.encoder.int_to_char[next_idx]

            generated.append(next_char)
            current_seq = current_seq[1:] + next_char

        return "".join(generated).strip()


if __name__ == "__main__":
    brain = TextBrain(seq_length=5)

    url = "https://wikipedia.org"
    article = brain.download_text(url)

    if len(article) < 200:
        article = (
            "Нейронная сеть это математическая модель, построенная по принципу "
            "организации биологических нейронных сетей. Искусственный нейрон "
            "получает входные сигналы, умножает их на веса, суммирует и передает "
            "результат через функцию активации. Обучение нейросети происходит "
            "путем подстройки весов для уменьшения ошибки предсказания."
        )

    brain.train(article, epochs=12, max_len=450)

    print("\n--- Генерация (температура 0.3) ---")
    print(brain.generate("Нейронная", length=100, temperature=0.3))

    print("\n--- Генерация (температура 0.7) ---")
    print(brain.generate("Нейронная", length=100, temperature=0.7))