import os
import sys
import importlib.util

# --- Универсальный поиск модулей (ПК + Android) ---
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
if os.path.exists("/storage/emulated/0"):
    for root, _, files in os.walk("/storage/emulated/0"):
        if any(f.startswith(("mlp_ai", "universal_mlp")) for f in files):
            if root not in sys.path:
                sys.path.insert(0, root)
            break

try:
    from universal_mlp import TextVectorizer, UniversalMLP
except ImportError:
    from mlp_ai_v4 import TextVectorizer, UniversalMLP

try:
    from micro_mlp import MicroMLP
except ImportError:
    for p in sys.path:
        if os.path.isdir(p):
            for fname in os.listdir(p):
                if fname.startswith("micro_mlp") and fname.endswith(".py"):
                    spec = importlib.util.spec_from_file_location("micro_mlp", os.path.join(p, fname))
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    MicroMLP = mod.MicroMLP
                    break

# --- Код самого теста ---
def run_nlp_demo():
    print("=== Тест 1: Умный дом (NLP + Экспорт в C++) ===")

    commands = [
        ("включи свет в комнате", 0), ("выключи лампу", 0), ("сделай поярче", 0),
        ("включи кондиционер", 1), ("очень жарко сделай прохладнее", 1), ("какая температура дома", 1),
        ("включи музыку", 2), ("поставь следующий трек", 2), ("сделай звук громче", 2),
    ]
    labels = ["Свет [0]", "Климат [1]", "Музыка [2]"]

    vectorizer = TextVectorizer()
    texts = [cmd[0] for cmd in commands]
    vocab_size = vectorizer.build_vocab(texts)

    X = [vectorizer.transform(t) for t in texts]
    y = [UniversalMLP.one_hot(cmd[1], len(labels)) for cmd in commands]

    print(f"Словарь: {vocab_size} слов. Обучаю модель...")
    trainer = UniversalMLP(layers=[vocab_size, 16, len(labels)], activation="relu", lr=0.05)
    trainer.fit(X, y, epochs=150, verbose=False)

    brain_path = os.path.join(current_dir, "smart_home_brain.json")
    header_path = os.path.join(current_dir, "smart_home.h")

    trainer.save(brain_path)
    micro_bot = MicroMLP.load(brain_path)

    test_phrases = ["включи пожалуйста лампу", "дома слишком жарко", "сделай музыку погромче"]

    print("\nПроверка работы MicroMLP:")
    for phrase in test_phrases:
        vec = vectorizer.transform(phrase)
        pred_idx = micro_bot.predict(vec)
        probs = micro_bot.predict_proba(vec)
        confidence = probs[pred_idx] * 100
        print(f"'{phrase}' -> {labels[pred_idx]} ({confidence:.1f}%)")

    micro_bot.export_c(header_path)
    print(f"\nГотово! C++ файл сохранен: {header_path}")

    if os.path.exists(brain_path): os.remove(brain_path)

if __name__ == "__main__":
    run_nlp_demo()