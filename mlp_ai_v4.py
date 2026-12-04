from collections import deque
import copy
import json
import math
from operator import mul
import random
import re


class UniversalMLP:
  """Версия 4.3: Полноценная библиотека ИИ на чистом Python (ускорение разреженных входов)."""

  def __init__(
      self,
      layers,
      activation="tanh",
      use_adam=True,
      lr=0.01,
      gamma=0.92,
      eps=0.65,
      eps_min=0.04,
      eps_decay=0.996,
      memory_size=600,
      dropout=0.0,
      target_sync=100,
  ):
    if len(layers) < 2:
      raise ValueError(
          "Архитектура layers должна содержать минимум 2 слоя: [входы, выходы]"
      )

    self.layers = list(layers)
    self.activation = activation
    self.use_adam = use_adam
    self.lr = lr
    self.gamma = gamma
    self.eps = eps
    self.eps_min = eps_min
    self.eps_decay = eps_decay
    self.dropout = max(0.0, min(0.8, dropout))
    self.target_sync = target_sync

    self.weights = []
    self.biases = []

    self.m_w, self.v_w = [], []
    self.m_b, self.v_b = [], []
    self.t = 0
    self.rl_steps = 0

    for i in range(len(layers) - 1):
      in_n = layers[i]
      out_n = layers[i + 1]
      scale = (
          math.sqrt(2.0 / in_n)
          if activation == "relu"
          else math.sqrt(1.0 / in_n)
      )

      w = [
          [random.uniform(-scale, scale) for _ in range(in_n)]
          for _ in range(out_n)
      ]
      b = [0.0] * out_n
      self.weights.append(w)
      self.biases.append(b)

      self.m_w.append([[0.0] * in_n for _ in range(out_n)])
      self.v_w.append([[0.0] * in_n for _ in range(out_n)])
      self.m_b.append([0.0] * out_n)
      self.v_b.append([0.0] * out_n)

    self.target_weights = copy.deepcopy(self.weights)
    self.target_biases = copy.deepcopy(self.biases)

    self.memory_size = memory_size
    self.memory = deque(maxlen=memory_size)

  def _validate_input(self, state):
    if len(state) != self.layers[0]:
      raise ValueError(
          f"Ошибка размера входа: ожидается {self.layers[0]} чисел, передано"
          f" {len(state)}"
      )

  @staticmethod
  def softmax(logits):
    max_v = max(logits)
    exp_fn = math.exp
    exps = [exp_fn(max(-20.0, min(20.0, v - max_v))) for v in logits]
    inv_total = 1.0 / sum(exps)
    return [e * inv_total for e in exps]

  @staticmethod
  def one_hot(index, num_classes):
    if not (0 <= index < num_classes):
      raise IndexError(f"Индекс {index} вне диапазона [0, {num_classes - 1}]")
    vec = [0.0] * num_classes
    vec[index] = 1.0
    return vec

  def _forward_custom(self, state, weights, biases, training=False):
    curr = list(state)
    activations = [curr]
    masks = []
    last_idx = len(weights) - 1
    is_relu = self.activation == "relu"
    tanh_fn = math.tanh
    use_drop = training and self.dropout > 0.0
    keep_prob = 1.0 - self.dropout
    scale_drop = 1.0 / keep_prob if use_drop else 1.0

    for layer_idx in range(len(weights)):
      w = weights[layer_idx]
      b = biases[layer_idx]

      if layer_idx == last_idx:
        curr = [sum(map(mul, curr, w_j)) + b_j for w_j, b_j in zip(w, b)]
      elif is_relu:
        curr = [
            x if (x := sum(map(mul, curr, w_j)) + b_j) > 0.0 else 0.01 * x
            for w_j, b_j in zip(w, b)
        ]
      else:
        curr = [
            tanh_fn(max(-20.0, min(20.0, sum(map(mul, curr, w_j)) + b_j)))
            for w_j, b_j in zip(w, b)
        ]

      if use_drop and layer_idx != last_idx:
        mask = [
            scale_drop if random.random() < keep_prob else 0.0
            for _ in range(len(curr))
        ]
        curr = [val * m for val, m in zip(curr, mask)]
        masks.append(mask)
      else:
        masks.append(None)

      activations.append(curr)

    return activations, masks

  def forward(self, state, training=False):
    self._validate_input(state)
    acts, _ = self._forward_custom(state, self.weights, self.biases, training)
    return acts

  def predict_proba(self, state):
    logits = self.forward(state, training=False)[-1]
    return self.softmax(logits)

  def predict(self, state):
    probs = self.predict_proba(state)
    return max(range(len(probs)), key=probs.__getitem__)

  def _apply_gradients(self, layer_idx, deltas, prev_act):
    w = self.weights[layer_idx]
    b = self.biases[layer_idx]
    lr = self.lr
    active_inputs = [i for i, val in enumerate(prev_act) if val != 0.0]

    if not self.use_adam:
      for j, d_j in enumerate(deltas):
        if d_j != 0.0:
          step = lr * d_j
          w_j = w[j]
          for i in active_inputs:
            w_j[i] += step * prev_act[i]
          b[j] += step
      return

    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
    inv_b1 = 1.0 / (1.0 - beta1**self.t)
    inv_b2 = 1.0 / (1.0 - beta2**self.t)
    sqrt_fn = math.sqrt

    mw, vw = self.m_w[layer_idx], self.v_w[layer_idx]
    mb, vb = self.m_b[layer_idx], self.v_b[layer_idx]

    for j, g_b in enumerate(deltas):
      if g_b == 0.0:
        continue

      mb_j = beta1 * mb[j] + 0.1 * g_b
      vb_j = beta2 * vb[j] + 0.001 * (g_b * g_b)
      mb[j], vb[j] = mb_j, vb_j
      b[j] += lr * (mb_j * inv_b1) / (sqrt_fn(vb_j * inv_b2) + eps_adam)

      w_j = w[j]
      mw_j = mw[j]
      vw_j = vw[j]
      for i in active_inputs:
        g_w = g_b * prev_act[i]
        m_val = beta1 * mw_j[i] + 0.1 * g_w
        v_val = beta2 * vw_j[i] + 0.001 * (g_w * g_w)
        mw_j[i] = m_val
        vw_j[i] = v_val
        w_j[i] += lr * (m_val * inv_b1) / (sqrt_fn(v_val * inv_b2) + eps_adam)

  def _backprop(self, acts, output_errors, masks=None):
    if self.use_adam:
      self.t += 1

    deltas = output_errors
    weights = self.weights
    is_relu = self.activation == "relu"

    for layer_idx in reversed(range(len(weights))):
      w = weights[layer_idx]
      prev_act = acts[layer_idx]

      if layer_idx > 0:
        layer_mask = masks[layer_idx - 1] if masks else None
        prev_deltas = []
        for i, p_a in enumerate(prev_act):
          m_i = layer_mask[i] if layer_mask is not None else 1.0
          if m_i == 0.0:
            prev_deltas.append(0.0)
            continue

          grad_sum = sum(deltas[j] * w[j][i] for j in range(len(w)))
          if is_relu:
            deriv = 1.0 if p_a > 0.0 else 0.01
          else:
            raw_act = p_a / m_i
            deriv = 1.0 - raw_act * raw_act

          prev_deltas.append(grad_sum * deriv * m_i)

      self._apply_gradients(layer_idx, deltas, prev_act)

      if layer_idx > 0:
        deltas = prev_deltas

  def choose_action(self, state, eval_mode=False):
    self._validate_input(state)
    if not eval_mode and random.random() < self.eps:
      return random.randrange(self.layers[-1])
    acts, _ = self._forward_custom(
        state, self.weights, self.biases, training=False
    )
    q_values = acts[-1]
    return max(range(self.layers[-1]), key=q_values.__getitem__)

  def remember(self, state, action, reward, next_state, done):
    self.memory.append((state, action, reward, next_state, done))

  def train_rl(self, batch_size=8):
    if len(self.memory) < batch_size * 2:
      return
    out_n = self.layers[-1]
    batch = random.sample(self.memory, batch_size)

    for state, act, reward, next_state, done in batch:
      if done:
        target = reward
      else:
        next_acts, _ = self._forward_custom(
            next_state, self.target_weights, self.target_biases, training=False
        )
        target = reward + self.gamma * max(next_acts[-1])

      acts, masks = self._forward_custom(
          state, self.weights, self.biases, training=True
      )
      err = max(-1.5, min(1.5, target - acts[-1][act]))
      errors = [0.0] * out_n
      errors[act] = err
      self._backprop(acts, errors, masks)

    self.rl_steps += 1
    if self.target_sync > 0 and self.rl_steps % self.target_sync == 0:
      self.sync_target()

  def sync_target(self):
    self.target_weights = copy.deepcopy(self.weights)
    self.target_biases = copy.deepcopy(self.biases)

  def decay_epsilon(self):
    self.eps = max(self.eps_min, self.eps * self.eps_decay)

  def train_supervised(self, inputs, target_vector):
    self._validate_input(inputs)
    acts, masks = self._forward_custom(
        inputs, self.weights, self.biases, training=True
    )
    probs = self.softmax(acts[-1])
    errors = [t - p for t, p in zip(target_vector, probs)]
    self._backprop(acts, errors, masks)

  def fit(self, X, y, epochs=100, shuffle=True, verbose=False):
    dataset = list(zip(X, y))
    for ep in range(1, epochs + 1):
      if shuffle:
        random.shuffle(dataset)
      for inputs, target in dataset:
        self.train_supervised(inputs, target)
      if verbose and (ep == 1 or ep % max(1, epochs // 5) == 0):
        print(f"Эпоха {ep}/{epochs} завершена")

  def save(self, filename="mlp_v4_brain.json"):
    data = {
        "version": "4.3",
        "layers": self.layers,
        "activation": self.activation,
        "use_adam": self.use_adam,
        "lr": self.lr,
        "dropout": self.dropout,
        "target_sync": self.target_sync,
        "memory_size": self.memory_size,
        "weights": self.weights,
        "biases": self.biases,
        "eps": self.eps,
        "t": self.t,
        "m_w": self.m_w,
        "v_w": self.v_w,
        "m_b": self.m_b,
        "v_b": self.v_b,
    }
    with open(filename, "w", encoding="utf-8") as f:
      json.dump(data, f)

  @classmethod
  def load(cls, filename="mlp_v4_brain.json"):
    with open(filename, "r", encoding="utf-8") as f:
      data = json.load(f)
    ai = cls(
        layers=data["layers"],
        activation=data.get("activation", "tanh"),
        use_adam=data.get("use_adam", True),
        lr=data.get("lr", 0.01),
        dropout=data.get("dropout", 0.0),
        target_sync=data.get("target_sync", 100),
        memory_size=data.get("memory_size", 600),
    )
    ai.weights = data["weights"]
    ai.biases = data["biases"]
    ai.eps = data.get("eps", ai.eps_min)
    ai.sync_target()

    if "t" in data and "m_w" in data:
      ai.t = data["t"]
      ai.m_w = data["m_w"]
      ai.v_w = data["v_w"]
      ai.m_b = data["m_b"]
      ai.v_b = data["v_b"]
    return ai


class TextVectorizer:
  """Встроенный помощник для превращения текста в числовые векторы."""

  def __init__(self):
    self.vocab = []
    self.word_to_idx = {}

  @staticmethod
  def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

  def build_vocab(self, texts):
    for text in texts:
      for w in self.tokenize(text):
        if w not in self.word_to_idx:
          self.word_to_idx[w] = len(self.vocab)
          self.vocab.append(w)
    return len(self.vocab)

  def transform(self, text):
    vec = [0.0] * len(self.vocab)
    for w in self.tokenize(text):
      idx = self.word_to_idx.get(w)
      if idx is not None:
        vec[idx] = 1.0
    return vec

  def save(self, filename="vocab.json"):
    with open(filename, "w", encoding="utf-8") as f:
      json.dump(self.vocab, f, ensure_ascii=False)

  @classmethod
  def load(cls, filename="vocab.json"):
    with open(filename, "r", encoding="utf-8") as f:
      vocab = json.load(f)
    vec = cls()
    vec.vocab = vocab
    vec.word_to_idx = {w: i for i, w in enumerate(vocab)}
    return vec