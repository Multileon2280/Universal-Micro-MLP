import os
import random
import sys

# --- Кроссплатформенный поиск твоих модулей (ПК + Android Pydroid 3) ---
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
# ----------------------------------------------------------------------


def run_rl_demo():
    print("=== Тест 2: Обучение с подкреплением (RL) + Защита датчиков ===")

    agent = UniversalMLP(
        layers=[2, 16, 2],
        activation="tanh",
        lr=0.01,
        eps=0.8,
        eps_decay=0.98,
        target_sync=50,
    )

    print("Агент учится держать баланс (300 эпизодов)...")
    for episode in range(300):
        pos = random.uniform(-0.5, 0.5)
        vel = 0.0

        for step in range(40):
            state = [pos, vel]
            action = agent.choose_action(state)

            force = -0.05 if action == 0 else 0.05
            vel = vel * 0.9 + force + random.uniform(-0.01, 0.01)
            pos += vel

            done = abs(pos) > 1.0
            reward = -1.0 if done else (1.0 - abs(pos))

            agent.remember(state, action, reward, [pos, vel], done)
            agent.train_rl(batch_size=8)

            if done:
                break
        agent.decay_epsilon()

    brain_path = os.path.join(current_dir, "balancer_brain.json")
    agent.save(brain_path)

    # Переносим обученные веса в MicroMLP
    robot_brain = MicroMLP.load(brain_path)

    print("\nТестируем поведение робота в MicroMLP:")
    act_right = robot_brain.predict([0.8, 0.1])
    print(f"Позиция +0.8 (уехал вправо) -> Действие: {act_right} (ожидается 0)")

    act_left = robot_brain.predict([-0.8, -0.1])
    print(f"Позиция -0.8 (уехал влево)  -> Действие: {act_left} (ожидается 1)")

    # Имитация сбоя физического датчика (NaN)
    broken_sensor = [float("nan"), 0.0]
    safe_action = robot_brain.predict_safe(broken_sensor, default_action=0)
    print(f"Сбой датчика [NaN, 0.0]     -> Безопасный выход: {safe_action}")

    if os.path.exists(brain_path):
        os.remove(brain_path)


if __name__ == "__main__":
    run_rl_demo()