from array import array
import math

try:
    import json
except ImportError:
    json = None

try:
    _tanh = math.tanh
except AttributeError:
    def _tanh(x):
        if x > 20.0:
            return 1.0
        if x < -20.0:
            return -1.0
        e2x = math.exp(2.0 * x)
        return (e2x - 1.0) / (e2x + 1.0)


class MicroMLP:
    """Кроссплатформенный движок ИИ с нулевой аллокацией памяти при инференсе."""

    def __init__(
        self,
        layers,
        activation="tanh",
        weights=None,
        biases=None,
        input_clip=10.0,
    ):
        self.layers = list(layers)
        self.activation = activation
        self.input_clip = input_clip

        if weights:
            self.weights = [
                [row if isinstance(row, array) else array("f", row) for row in layer]
                for layer in weights
            ]
        else:
            self.weights = []

        if biases:
            self.biases = [
                b if isinstance(b, array) else array("f", b)
                for b in biases
            ]
        else:
            self.biases = []

        max_size = max(self.layers)
        self._buf_a = array("f", [0.0] * max_size)
        self._buf_b = array("f", [0.0] * max_size)
        self._out_buf = [0.0] * self.layers[-1]

    def _fill_input_buffer(self, state):
        if not self.weights:
            raise RuntimeError("Сеть не инициализирована: отсутствуют веса")
        if not isinstance(state, (list, tuple, array)):
            raise TypeError("Входные данные должны быть списком, кортежем или array")
        if len(state) != self.layers[0]:
            raise ValueError(
                "Ожидается {} входов, получено {}".format(self.layers[0], len(state))
            )

        limit = self.input_clip
        buf = self._buf_a
        for i in range(len(state)):
            x = state[i]
            if not isinstance(x, (int, float)) or isinstance(x, bool):
                raise ValueError("Некорректное значение с датчика: {}".format(x))
            if math.isnan(x) or math.isinf(x):
                raise ValueError("Обнаружен NaN или Inf на входе: {}".format(x))
            val = float(x)
            if limit is not None:
                if val > limit:
                    val = limit
                elif val < -limit:
                    val = -limit
            buf[i] = val

    def forward(self, state):
        self._fill_input_buffer(state)

        src = self._buf_a
        dst = self._buf_b
        last_idx = len(self.weights) - 1
        is_relu = self.activation == "relu"
        tanh_fn = _tanh

        for idx in range(len(self.weights)):
            w = self.weights[idx]
            b = self.biases[idx]
            in_len = self.layers[idx]
            out_len = self.layers[idx + 1]
            is_last = idx == last_idx

            for j in range(out_len):
                w_j = w[j]
                acc = b[j]
                for i in range(in_len):
                    acc += src[i] * w_j[i]

                if is_last:
                    dst[j] = acc
                elif is_relu:
                    dst[j] = acc if acc > 0.0 else 0.01 * acc
                else:
                    if acc > 20.0:
                        acc = 20.0
                    elif acc < -20.0:
                        acc = -20.0
                    dst[j] = tanh_fn(acc)

            src, dst = dst, src

        out_size = self.layers[-1]
        for k in range(out_size):
            self._out_buf[k] = src[k]
        return self._out_buf

    def predict_proba(self, state):
        logits = self.forward(state)
        max_v = max(logits)
        exps = []
        total = 0.0
        for v in logits:
            diff = v - max_v
            if diff < -20.0:
                diff = -20.0
            e = math.exp(diff)
            exps.append(e)
            total += e
        return [e / total for e in exps]

    def predict(self, state):
        logits = self.forward(state)
        best_idx = 0
        best_val = logits[0]
        for i in range(1, len(logits)):
            if logits[i] > best_val:
                best_val = logits[i]
                best_idx = i
        return best_idx

    def predict_safe(self, state, default_action=0):
        """Безопасное предсказание: при сбое датчика вернет команду по умолчанию."""
        try:
            return self.predict(state)
        except (ValueError, TypeError, RuntimeError):
            return default_action
    @classmethod
    def load(cls, filename="mlp_v4_brain.json", input_clip=10.0):
        if json is None:
            raise RuntimeError("Модуль json недоступен в этой прошивке. Используйте export_py()")
        with open(filename, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            layers=data["layers"],
            activation=data.get("activation", "tanh"),
            weights=data["weights"],
            biases=data["biases"],
            input_clip=input_clip,
        )

    def save_lite(self, filename="micro_brain.json", precision=4):
        if json is None:
            raise RuntimeError("Модуль json недоступен в этой прошивке")
        w_round = [
            [[round(val, precision) for val in row] for row in layer]
            for layer in self.weights
        ]
        b_round = [[round(val, precision) for val in b] for b in self.biases]
        data = {
            "layers": self.layers,
            "activation": self.activation,
            "weights": w_round,
            "biases": b_round,
        }
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, separators=(",", ":"))

    def export_py(self, filename="brain_data.py", precision=4):
        with open(filename, "w", encoding="utf-8") as f:
            f.write("from array import array\n\n")
            f.write("LAYERS = {}\n".format(self.layers))
            f.write("ACTIVATION = '{}'\n\n".format(self.activation))
            f.write("WEIGHTS = [\n")
            for layer in self.weights:
                f.write("    [\n")
                for row in layer:
                    vals = [round(v, precision) for v in row]
                    f.write("        array('f', {}),\n".format(vals))
                f.write("    ],\n")
            f.write("]\n\n")
            f.write("BIASES = [\n")
            for b in self.biases:
                vals = [round(v, precision) for v in b]
                f.write("    array('f', {}),\n".format(vals))
            f.write("]\n")

    def export_c(self, filename="micro_brain.h", precision=5):
        """Генерирует автономный заголовочный файл C/C++ для Arduino, STM32 и ESP-IDF."""
        flat_w = []
        flat_b = []
        for layer in self.weights:
            for row in layer:
                for val in row:
                    flat_w.append(str(round(val, precision)) + "f")
        for b in self.biases:
            for val in b:
                flat_b.append(str(round(val, precision)) + "f")

        max_nodes = max(self.layers)
        num_layers = len(self.layers)
        layers_str = ", ".join(str(x) for x in self.layers)
        is_relu = 1 if self.activation == "relu" else 0
        clip_val = "1000000.0f" if self.input_clip is None else str(float(self.input_clip)) + "f"

        lines = [
            "#ifndef MICRO_BRAIN_H",
            "#define MICRO_BRAIN_H",
            "",
            "#include <math.h>",
            "",
            "#define MLP_NUM_LAYERS {}".format(num_layers),
            "#define MLP_MAX_NODES {}".format(max_nodes),
            "#define MLP_IS_RELU {}".format(is_relu),
            "#define MLP_INPUT_CLIP {}".format(clip_val),
            "",
            "static const int MLP_LAYERS[MLP_NUM_LAYERS] = {{{}}};".format(layers_str),
            "static const float MLP_WEIGHTS[] = {{{}}};".format(", ".join(flat_w)),
            "static const float MLP_BIASES[] = {{{}}};".format(", ".join(flat_b)),
            "",
            "static inline void mlp_forward(const float* input, float* output) {",
            "    float buf_a[MLP_MAX_NODES];",
            "    float buf_b[MLP_MAX_NODES];",
            "    float* src = buf_a;",
            "    float* dst = buf_b;",
            "    int in_size = MLP_LAYERS[0];",
            "",
            "    for (int i = 0; i < in_size; i++) {",
            "        float v = input[i];",
            "        if (isnan(v) || isinf(v)) v = 0.0f;",
            "        if (v > MLP_INPUT_CLIP) v = MLP_INPUT_CLIP;",
            "        if (v < -MLP_INPUT_CLIP) v = -MLP_INPUT_CLIP;",
            "        src[i] = v;",
            "    }",
            "",
            "    int w_offset = 0;",
            "    int b_offset = 0;",
            "    int last_idx = MLP_NUM_LAYERS - 2;",
            "",
            "    for (int l = 0; l <= last_idx; l++) {",
            "        int n_in = MLP_LAYERS[l];",
            "        int n_out = MLP_LAYERS[l + 1];",
            "        for (int j = 0; j < n_out; j++) {",
            "            float acc = MLP_BIASES[b_offset + j];",
            "            for (int i = 0; i < n_in; i++) {",
            "                acc += src[i] * MLP_WEIGHTS[w_offset + j * n_in + i];",
            "            }",
            "            if (l == last_idx) {",
            "                dst[j] = acc;",
            "            } else if (MLP_IS_RELU) {",
            "                dst[j] = (acc > 0.0f) ? acc : (0.01f * acc);",
            "            } else {",
            "                if (acc > 20.0f) acc = 20.0f;",
            "                if (acc < -20.0f) acc = -20.0f;",
            "                dst[j] = tanhf(acc);",
            "            }",
            "        }",
            "        w_offset += n_in * n_out;",
            "        b_offset += n_out;",
            "        float* tmp = src; src = dst; dst = tmp;",
            "    }",
            "",
            "    int out_size = MLP_LAYERS[MLP_NUM_LAYERS - 1];",
            "    for (int k = 0; k < out_size; k++) output[k] = src[k];",
            "}",
            "",
            "static inline int mlp_predict(const float* input) {",
            "    int out_size = MLP_LAYERS[MLP_NUM_LAYERS - 1];",
            "    float out[MLP_MAX_NODES];",
            "    mlp_forward(input, out);",
            "    int best = 0;",
            "    for (int i = 1; i < out_size; i++) {",
            "        if (out[i] > out[best]) best = i;",
            "    }",
            "    return best;",
            "}",
            "",
            "#endif",
        ]

        with open(filename, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")