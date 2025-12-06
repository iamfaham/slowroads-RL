import gymnasium as gym
from gymnasium import spaces
import numpy as np
from playwright.sync_api import sync_playwright
import time


class SlowRoadsEnv(gym.Env):
    def __init__(self, headless=False):
        super(SlowRoadsEnv, self).__init__()

        # --- 1. ACTION & OBSERVATION ---
        self.action_space = spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32
        )

        # --- 2. LOGIC COUNTERS ---
        self.off_road_steps = 0
        self.max_off_road_steps = 40  # 2.0 seconds Grace Period

        self.low_speed_steps = 0
        self.max_low_speed_steps = 60  # 3.0 seconds Anti-Camp

        # --- 3. BROWSER SETUP ---
        self.p = sync_playwright().start()
        self.browser = self.p.chromium.launch(
            headless=headless, args=["--start-maximized"]
        )
        self.context = self.browser.new_context(no_viewport=True)
        self.page = self.context.new_page()

        # --- 4. INJECT SCRIPTS ---
        self.page.add_init_script(
            """
            window.sceneCaptured = false;
            Object.defineProperty(Object.prototype, 'isScene', {
                set: function(value) {
                    if (value === true && !window.sceneCaptured) {
                        window.GAME_SCENE = this;
                        window.sceneCaptured = true;
                        console.log("✅ PYTHON HOOK: Scene Captured!");
                        this._isScene = true;
                    } else {
                        this._isScene = value;
                    }
                },
                get: function() { return this._isScene; },
                configurable: true
            });
            window.getGameState = function() {
                if (!window.PLAYER_CAR) return null;
                const c = window.PLAYER_CAR;
                return {
                    offset: c.driveLaneOffset || 0,
                    speed: (c.speed || 0) / 50.0, 
                    onRoad: c.onRoad ? 1.0 : 0.0,
                    wrongWay: c.wrongWay ? 1.0 : 0.0,
                    heading: c.rotation.y,
                    crashed: (c.speed < 1 && !c.onRoad)
                };
            };
        """
        )

        print("🚀 Launching SlowRoads.io...")
        self.page.goto("https://slowroads.io")
        self._wait_for_car_identification()
        self.current_keys = {"w": False, "s": False, "a": False, "d": False}

    def _wait_for_car_identification(self):
        print("Waiting for Scene...")
        try:
            self.page.wait_for_function(
                "() => window.GAME_SCENE !== undefined", timeout=60000
            )
        except:
            print("❌ Timeout. Refreshing page...")
            self.page.reload()
            return self._wait_for_car_identification()

        print("✅ Scene found. Waiting for you to drive...")

        self.page.evaluate(
            """() => {
            window.snapshot = window.GAME_SCENE.children.map(c => ({
                uuid: c.uuid, 
                pos: c.position.clone()
            }));
        }"""
        )

        while True:
            self.page.keyboard.press("w")
            found = self.page.evaluate(
                """() => {
                if (!window.snapshot) return false;
                let found = false;
                window.GAME_SCENE.children.forEach(c => {
                    let snap = window.snapshot.find(s => s.uuid === c.uuid);
                    if (snap && c.position.distanceTo(snap.pos) > 1.0) {
                        window.PLAYER_CAR = c;
                        found = true;
                    }
                });
                return found;
            }"""
            )
            if found:
                print("🏎️ CAR IDENTIFIED!")
                break
            time.sleep(1)

    def _respawn_car(self):
        """
        Robust Reset: Clicks screen to focus, then holds 'R'.
        This fixes the issue where the car wasn't resetting.
        """
        try:
            self.page.mouse.click(960, 540)
        except:
            pass

        # Hold R for 0.2s to ensure the game loop catches it
        self.page.keyboard.down("r")
        time.sleep(0.2)
        self.page.keyboard.up("r")

        # Wait for physics to settle
        time.sleep(1.0)
        self.current_keys = {"w": False, "s": False, "a": False, "d": False}

    def step(self, action):
        self._apply_keys(action)
        time.sleep(0.05)

        data = self.page.evaluate("window.getGameState()")
        if not data:
            return np.zeros(5, dtype=np.float32), 0, True, False, {}

        obs = np.array(
            [
                data["offset"],
                data["heading"],
                data["speed"],
                data["onRoad"],
                data["wrongWay"],
            ],
            dtype=np.float32,
        )

        reward = 0
        terminated = False

        # --- REWARDS ---
        # 1. Speed is good
        reward += data["speed"] * 2.5

        # 2. Stay in center (Penalty scales with distance)
        reward -= abs(data["offset"]) * 0.5

        # 3. WRONG WAY (Instakill)
        if data["wrongWay"] == 1.0:
            reward = -20.0
            terminated = True
            print("💀 Failed: Wrong Way")

        # 4. LOW SPEED / STUCK
        if data["speed"] < 0.05 and data["onRoad"] == 1.0:
            self.low_speed_steps += 1
            if self.low_speed_steps > self.max_low_speed_steps:
                reward = -20.0
                terminated = True
                print("💀 Failed: Too Slow")
        else:
            self.low_speed_steps = 0

        # 5. OFF ROAD (Grace Period Logic)
        if data["onRoad"] == 0.0:
            self.off_road_steps += 1
            reward -= 2.0  # Continuous pain

            # If off-road > 2 seconds, Game Over
            if self.off_road_steps > self.max_off_road_steps:
                print("💀 Failed: Off-road too long")
                reward = -50.0
                terminated = True
        else:
            # If we recover, reset counter
            self.off_road_steps = 0

        # 6. CRITICAL CRASH
        if data["crashed"]:
            reward = -50.0
            terminated = True

        return obs, reward, terminated, False, {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # ALWAYS Respawn on reset to guarantee clean state
        self._respawn_car()

        self.off_road_steps = 0
        self.low_speed_steps = 0

        return np.zeros(5, dtype=np.float32), {}

    def _apply_keys(self, action):
        steer, gas = float(action[0]), float(action[1])
        new_keys = {"w": False, "s": False, "a": False, "d": False}
        if steer < -0.1:
            new_keys["a"] = True
        elif steer > 0.1:
            new_keys["d"] = True
        if gas > 0.1:
            new_keys["w"] = True
        elif gas < -0.1:
            new_keys["s"] = True
        for key, pressed in new_keys.items():
            if pressed and not self.current_keys[key]:
                self.page.keyboard.down(key)
            elif not pressed and self.current_keys[key]:
                self.page.keyboard.up(key)
        self.current_keys = new_keys

    def close(self):
        self.browser.close()
        self.p.stop()
