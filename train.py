import os
import time
from stable_baselines3 import PPO
from slowroads_env import SlowRoadsEnv

# --- CONFIGURATION ---
models_dir = "models/PPO"
log_dir = "logs"

if not os.path.exists(models_dir):
    os.makedirs(models_dir)

if not os.path.exists(log_dir):
    os.makedirs(log_dir)

# --- 1. SETUP ENVIRONMENT ---
# We always create a fresh environment (Body)
env = SlowRoadsEnv(headless=False)

# --- 2. MENU SYSTEM ---
print("\n" + "=" * 50)
print("🤖 SLOWROADS AI TRAINER")
print("=" * 50)
print("1. ⭐ Start FRESH Training (New Brain)")
print("2. 📂 RESUME from Saved Model (Load Brain)")
print("=" * 50)

choice = input("👉 Enter 1 or 2: ").strip()

current_timesteps = 0

if choice == "2":
    # --- RESUME LOGIC ---
    print("\n📂 Available Models:")
    # Get all zip files and sort them numerically
    files = [f for f in os.listdir(models_dir) if f.endswith(".zip")]

    if not files:
        print("❌ No models found in models/PPO/ folder! Starting fresh instead.")
        model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=log_dir)
    else:
        # Sort files by the number in their name
        try:
            files.sort(key=lambda x: int(x.replace(".zip", "")))
        except ValueError:
            pass  # If filenames aren't numbers, just ignore sorting

        print(f"   {files}")

        # Ask user which one to load
        model_name = input(
            "\n👉 Enter the model number to load (e.g. 50000): "
        ).replace(".zip", "")
        model_path = f"{models_dir}/{model_name}"

        if not os.path.exists(model_path + ".zip"):
            print(f"❌ File {model_path}.zip not found.")
            exit()

        print(f"🧠 Loading Brain from: {model_path}.zip...")

        # LOAD THE MODEL
        model = PPO.load(model_path, env=env)

        # Try to parse the step count so we continue numbering correctly
        try:
            current_timesteps = int(model_name)
        except ValueError:
            current_timesteps = 0

        print(f"✅ Resume successful! Continuing from step {current_timesteps}...")

else:
    # --- NEW TRAINING LOGIC ---
    print("\n🧠 Initializing NEW PPO Model...")
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=0.0003,
        ent_coef=0.01,  # Encourages exploration
        tensorboard_log=log_dir,
    )
    current_timesteps = 0


# --- 3. TRAINING LOOP ---
TIMESTEPS_PER_SAVE = 10000

print("\n🚀 TRAINING STARTED")
print("   (Press Ctrl+C in this terminal to pause/stop safely)")
print(f"   Saving every {TIMESTEPS_PER_SAVE} steps.\n")

while True:
    try:
        # Train for a chunk of steps
        model.learn(total_timesteps=TIMESTEPS_PER_SAVE, reset_num_timesteps=False)

        # Update our counter
        current_timesteps += TIMESTEPS_PER_SAVE

        # Save the model
        save_path = f"{models_dir}/{current_timesteps}"
        model.save(save_path)
        print(f"💾 Saved Checkpoint: {save_path}.zip")

    except KeyboardInterrupt:
        print("\n\n🛑 MANUAL STOP DETECTED!")
        print("💾 Saving emergency backup before exiting...")
        model.save(f"{models_dir}/emergency_save")
        print("✅ Saved. Exiting now. Goodnight! 🌙")
        break

env.close()
