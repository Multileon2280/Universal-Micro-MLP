# 🧠 Universal & Micro MLP

Библиотека искусственного интеллекта на чистом Python без использования тяжелых фреймворков (NumPy, TensorFlow, PyTorch). 

Проект разделен на два движка для максимальной эффективности:
*   **UniversalMLP** — обучение сетей на ПК или смартфоне (Supervised Learning и Reinforcement Learning).
*   **MicroMLP** — сверхлегкий движок для запуска готовых моделей на микроконтроллерах (ESP32, Arduino, STM32).

---

## 🌍 Языки / Languages

<details>
<summary>🇬🇧 <b>English Description</b></summary>

A lightweight, pure Python neural network library built from scratch.
*   **UniversalMLP**: For training networks using Supervised Learning and Reinforcement Learning (Deep Q-Learning).
*   **MicroMLP**: A zero-allocation inference engine for microcontrollers. Supports export to C++ and MicroPython.

</details>

<details>
<summary>🇪🇸 <b>Descripción en Español</b></summary>

Una biblioteca de redes neuronales en Python puro, sin dependencias pesadas.
*   **UniversalMLP**: Para entrenar redes usando Aprendizaje Supervisado y Aprendizaje por Refuerzo.
*   **MicroMLP**: Un motor de inferencia de cero asignación de memoria para microcontroladores. Exporta a C++ y MicroPython.

</details>

---

## 🚀 Ключевые возможности

*   **Zero-Allocation Inference:** Движок `MicroMLP` использует фиксированные буферы памяти (пинг-понг), что предотвращает зависания сборщика мусора на микроконтроллерах.
*   **Adam Optimizer:** Встроенный адаптивный оптимизатор для быстрого и стабильного обучения.
*   **Dropout & Target Network:** Механизмы защиты от переобучения и стабилизации обучения с подкреплением (Deep Q-Learning).
*   **Универсальный экспорт:** Генерация автономных файлов `.h` (для C++) и `.py` (для MicroPython) с автоматическим округлением весов для экономии памяти.
*   **Безопасность (Fail-Safe):** Функция `predict_safe()` защищает робота от сбоев датчиков (обрезка выбросов, защита от `NaN` и `Inf`).

---

## 📂 Структура проекта

*   `mlp_ai_v4.py` — Основной движок обучения (UniversalMLP).
*   `micro_mlp.py` — Легкий движок для микроконтроллеров (MicroMLP).
*   `text_ai.py` — Пример работы с текстом (NLP + генерация).
*   `example_rl.py` — Пример обучения с подкреплением (Балансир).
*   `example_nlp.py` — Пример классификации команд (Умный дом).
*   `test_c_export.py` — Тесты, доказывающие точность экспорта (Python vs C++).

---

## ⚠️ Правила безопасности и использования

Этот проект предназначен для работы с **реальным физическим оборудованием** (микроконтроллеры, моторы, датчики). Пожалуйста, соблюдайте следующие правила:

1.  **Берегите платы:** Автор не несет ответственности за сгоревшие Arduino, ESP32 или Raspberry Pi. Всегда проверяйте схемы подключения перед подачей питания (не соединяйте GND и VCC напрямую!).
2.  **Безопасность роботов:** При управлении физическими роботами (машинками, манипуляторами) всегда используйте функцию `predict_safe()`. Если датчик сломается, сеть должна выдать команду «остановиться», а не «ехать на максимальной скорости».
3.  **Использование по назначению:** Не используйте данный код для создания систем вооружения или устройств, способных нанести вред людям.

---

## 🤝 Как внести свой вклад (Contributing)

Если вы хотите помочь проекту:
*   Сообщайте об ошибках (Bugs) в разделе **Issues**.
*   Предлагайте новые идеи (Features).
*   Делайте форки (Fork) и отправляйте пул-реквесты (Pull Requests) с улучшениями.

---

## ⚠️ Лицензия
Проект распространяется под лицензией **MIT**. 
Вы можете свободно использовать, изменять и распространять этот код.
