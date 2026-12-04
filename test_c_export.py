import math
import os
import random
import re
import sys

# --- Поиск твоих модулей (ПК + Android Pydroid 3) ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
for path in [current_dir, parent_dir]:
    if path not in sys.path:
        sys.path.insert(0, path)

if os.path.exists("/storage/emulated/0"):
    for root, _, files in os.walk("/storage/emulated/0"):
        if any(f.startswith(("mlp_ai", "universal_mlp")) for f in files):
            if root not in sys.path:
                sys.path.insert(0, root)
            break

try:
    from universal_mlp import UniversalMLP
except ImportError:
    from mlp_ai_v4 import UniversalMLP

try:
    from micro_mlp import MicroMLP
except ImportError:
    import importlib.util

    for p in sys.path:
        if os.path.isdir(p):
            for fname in os.listdir(p):
                if fname.startswith("micro_mlp") and fname.endswith(".py"):
                    spec = importlib.util.spec_from_file_location(
                        "micro_mlp", os.path.join(p, fname)
                    )
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    MicroMLP = mod.MicroMLP
                    break
# -----------------------------------------------------


def simulate_c_header(header_path, sensor_input):
    """Парсит сгенерированный .h файл и выполняет точную копию C-функции mlp_forward."""
    with open(header_path, "r", encoding="utf-8") as f:
        code = f.read()

    # Извлекаем директивы #define и массивы из C-кода
    is_relu = int(re.search(r"#define MLP_IS_RELU (\d+)", code).group(1))
    clip = float(re.search(r"#define MLP_INPUT_CLIP ([0-9.]+)f", code).group(1))

    layers_raw = re.search(r"MLP_LAYERS\[\w+\] = \{([^}]+)\}", code).group(1)
    layers = [int(x.strip()) for x in layers_raw.split(",")]

    weights_raw = re.search(r"MLP_WEIGHTS\[\] = \{([^}]+)\}", code).group(1)
    weights = [float(x.strip().rstrip("f")) for x in weights_raw.split(",")]

    biases_raw = re.search(r"MLP_BIASES\[\] = \{([^}]+)\}", code).group(1)
    biases = [float(x.strip().rstrip("f")) for x in biases_raw.split(",")]

    # Эмуляция C-логики (1 в 1 как в твоем export_c)
    src = []
    for v in sensor_input:
        if math.isnan(v) or math.isinf(v):
            v = 0.0
        v = max(-clip, min(clip, v))
        src.append(v)

    w_offset = 0
    b_offset = 0
    last_idx = len(layers) - 2

    for l in range(last_idx + 1):
        n_in = layers[l]
        n_out = layers[l + 1]
        dst = [0.0] * n_out
        for j in range(n_out):
            acc = biases[b_offset + j]
            for i in range(n_in):
                acc += src[i] * weights[w_offset + j * n_in + i]
            if l == last_idx:
                dst[j] = acc
            elif is_relu:
                dst[j] = acc if acc > 0.0 else (0.01 * acc)
            else:
                acc = max(-20.0, min(20.0, acc))
                dst[j] = math.tanh(acc)
        w_offset += n_in * n_out
        b_offset += n_out
        src = dst

    return src


def run_export_verification():
    print("=== Тест 3: Проверка C++ и MicroPython экспортеров ===")

    for act in ["tanh", "relu"]:
        print(f"\nПроверка архитектуры [4, 8, 5, 3] с активацией '{act}':")

        # 1. Создаем модель со случайными весами (3 слоя связей!)
        trainer = UniversalMLP(layers=[4, 8, 5, 3], activation=act)
        json_file = os.path.join(current_dir, "tmp_brain.json")
        c_file = os.path.join(current_dir, "tmp_brain.h")
        py_file = os.path.join(current_dir, "tmp_brain_data.py")

        trainer.save(json_file)

        # 2. Загружаем в MicroMLP и экспортируем в C++ и Python
        micro = MicroMLP.load(json_file)
        micro.export_c(c_file, precision=6)
        micro.export_py(py_file, precision=6)

        # 3. Проверяем импорт сгенерированного Python-файла (без JSON)
        import importlib.util

        spec = importlib.util.spec_from_file_location("tmp_brain_data", py_file)
        py_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(py_mod)
        micro_from_py = MicroMLP(
            layers=py_mod.LAYERS,
            activation=py_mod.ACTIVATION,
            weights=py_mod.WEIGHTS,
            biases=py_mod.BIASES,
        )

        # 4. Подаем случайные данные с датчиков и сравниваем выходы
        test_input = [random.uniform(-5.0, 5.0) for _ in range(4)]

        out_micro = micro.forward(test_input)
        out_py_export = micro_from_py.forward(test_input)
        out_c_header = simulate_c_header(c_file, test_input)

        max_diff_c = max(abs(a - b) for a, b in zip(out_micro, out_c_header))
        max_diff_py = max(abs(a - b) for a, b in zip(out_micro, out_py_export))

        print(f"  Выход MicroMLP:   {[round(x, 5) for x in out_micro]}")
        print(f"  Выход C++ (.h):   {[round(x, 5) for x in out_c_header]}")
        print(f"  Расхождение C++:  {max_diff_c:.8f}")
        print(f"  Расхождение .py:  {max_diff_py:.8f}")

        assert max_diff_c < 1e-4, "Ошибка в генерации C-кода!"
        assert max_diff_py < 1e-4, "Ошибка в генерации Python-кода!"

        # Убираем временные файлы
        for f in [json_file, c_file, py_file]:
            if os.path.exists(f):
                os.remove(f)

    print("\nУСПЕХ! C++ заголовок и автономный Python-экспорт работают 1 в 1!")


if __name__ == "__main__":
    run_export_verification()