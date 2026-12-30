# -*- coding: utf-8 -*-
"""
Учебный автопилот для 3D-раннера с камерой сзади.

Запуск:
    python runner_autopilot.py --select   # выбрать ROI мышкой
    python runner_autopilot.py            # основной режим

Клавиши: F5 - откалибровать цвета дороги, F6 - старт/пауза, F7 - выход,
         F8/F9 - задержка прыжка -/+, F10/F11 - кулдаун -/+.
"""

import argparse
import ctypes
import queue
import sys
import time

import cv2
import numpy as np

# ===================== РЕЖИМ =====================
DETECT_MODE = "both"        # "gap" (обрыв), "obstacle" (препятствие), "both"

# ===================== ROI (вставьте значения из --select) =====================
ROI_TOP = 420
ROI_LEFT = 760
ROI_WIDTH = 400
ROI_HEIGHT = 220

# ===================== ТАЙМИНГИ =====================
JUMP_DELAY = 0.08           # пауза между обнаружением и прыжком, с
COOLDOWN = 0.55             # минимум между прыжками, с
KEY_HOLD = 0.07             # удержание пробела, с
AUTO_HOLD_W = True          # зажимать W, пока скрипт активен
DEBUG_MODE = True           # окно отладки

# ===================== ДЕТЕКЦИЯ =====================
# Зона срабатывания внутри ROI (доли высоты): 0.0 - верх (далеко), 1.0 - низ (близко)
ZONE_TOP = 0.45
ZONE_BOTTOM = 1.00

TRIGGER_RATIO_GAP = 0.35    # доля "неба" в зоне для прыжка
TRIGGER_RATIO_OBST = 0.12   # доля самого большого "чужого" пятна в зоне
CONFIRM_FRAMES = 2          # столько кадров подряд должно сработать (антишум)
BLUR_KSIZE = 5              # размытие против снега (нечётное число)

# Небо/пропасть: тёмное И гладкое
SKY_V_MAX = 90              # яркость (V из HSV) не выше
SKY_STD_MAX = 9.0           # локальный разброс яркости не выше
SKY_H_RANGE = (100, 170)    # оттенок: синий..фиолетовый (OpenCV: 0..179)
SKY_BLACK_V = 45            # почти чёрное считаем небом при любом оттенке

# Препятствие: цвет далёк от всех цветов дороги (пространство Lab)
OBST_COLOR_DIST = 28.0
ROAD_CLUSTERS = 5           # сколько опорных цветов дороги запоминать

# Жёлтые стрелки ускорения - не препятствие
YELLOW_LOW = (15, 90, 120)
YELLOW_HIGH = (40, 255, 255)

LOOP_SLEEP = 0.005


def set_dpi_awareness():
    """Без этого Windows с масштабом 125/150% сдвигает координаты."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


class Detector:
    def __init__(self):
        self.road_colors = None   # опорные цвета дороги в Lab

    @staticmethod
    def _blur(frame):
        return cv2.GaussianBlur(frame, (BLUR_KSIZE, BLUR_KSIZE), 0)

    @staticmethod
    def _zone(height):
        return int(height * ZONE_TOP), int(height * ZONE_BOTTOM)

    @staticmethod
    def sky_mask(blurred):
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        h, v = hsv[:, :, 0], hsv[:, :, 2]
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY).astype(np.float32)
        # Локальное стандартное отклонение: sqrt(E[x^2] - E[x]^2)
        mean = cv2.boxFilter(gray, -1, (15, 15))
        mean_sq = cv2.boxFilter(gray * gray, -1, (15, 15))
        std = np.sqrt(np.maximum(mean_sq - mean * mean, 0))

        dark_blue = (v <= SKY_V_MAX) & (h >= SKY_H_RANGE[0]) & (h <= SKY_H_RANGE[1])
        mask = (dark_blue | (v <= SKY_BLACK_V)) & (std <= SKY_STD_MAX)
        mask = mask.astype(np.uint8) * 255
        # Убираем одиночные точки (звёзды, снег)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    def calibrate(self, frame):
        """Запоминает цвета чистой дороги. Вызывать, когда в ROI нет опасностей."""
        blurred = self._blur(frame)
        lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        road = (self.sky_mask(blurred) == 0) & (cv2.inRange(hsv, YELLOW_LOW, YELLOW_HIGH) == 0)
        pixels = lab[road].astype(np.float32)
        if len(pixels) < frame.shape[0] * frame.shape[1] * 0.5:
            return False          # дороги в кадре мало - калибровка отклонена
        step = max(1, len(pixels) // 5000)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, _, centers = cv2.kmeans(pixels[::step], ROAD_CLUSTERS, None,
                                   criteria, 3, cv2.KMEANS_PP_CENTERS)
        self.road_colors = centers
        return True

    def obstacle_mask(self, blurred, sky):
        if self.road_colors is None:
            return np.zeros(sky.shape, np.uint8)
        lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB).astype(np.float32)
        dist = np.full(sky.shape, np.inf, np.float32)
        for color in self.road_colors:
            dist = np.minimum(dist, np.linalg.norm(lab - color, axis=2))
        mask = (dist > OBST_COLOR_DIST).astype(np.uint8) * 255
        yellow = cv2.inRange(cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV),
                             YELLOW_LOW, YELLOW_HIGH)
        yellow = cv2.dilate(yellow, np.ones((9, 9), np.uint8))   # вместе с каймой
        mask[(yellow > 0) | (sky > 0)] = 0
        # Открытие стирает тонкие линии и снежинки
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))

    def analyze(self, frame, mode):
        blurred = self._blur(frame)
        y1, y2 = self._zone(frame.shape[0])
        sky = self.sky_mask(blurred)
        obst = self.obstacle_mask(blurred, sky)

        gap_ratio = float(np.count_nonzero(sky[y1:y2])) / sky[y1:y2].size

        # Для препятствия берём самое большое связное пятно, а не сумму мусора
        count, _, stats, _ = cv2.connectedComponentsWithStats(obst[y1:y2], connectivity=8)
        largest = stats[1:, cv2.CC_STAT_AREA].max() if count > 1 else 0
        obst_ratio = float(largest) / obst[y1:y2].size

        # Плотность краёв - только для информации в окне отладки
        edges = cv2.Canny(cv2.cvtColor(blurred[y1:y2], cv2.COLOR_BGR2GRAY), 50, 150)
        edge_ratio = float(np.count_nonzero(edges)) / edges.size

        gap_hit = mode in ("gap", "both") and gap_ratio >= TRIGGER_RATIO_GAP
        obst_hit = mode in ("obstacle", "both") and obst_ratio >= TRIGGER_RATIO_OBST
        return {"gap_ratio": gap_ratio, "obst_ratio": obst_ratio,
                "edge_ratio": edge_ratio, "gap_hit": gap_hit, "obst_hit": obst_hit,
                "sky": sky, "obst": obst, "zone": (y1, y2)}


def draw_debug(frame, res, state):
    view = frame.copy()
    view[res["sky"] > 0] = (0, 0, 255)         # небо - красным
    view[res["obst"] > 0] = (0, 255, 0)        # препятствие - зелёным
    view = cv2.addWeighted(view, 0.55, frame, 0.45, 0)
    y1, y2 = res["zone"]
    color = (0, 0, 255) if (res["gap_hit"] or res["obst_hit"]) else (255, 255, 255)
    cv2.rectangle(view, (0, y1), (view.shape[1] - 1, y2 - 1), color, 2)

    width = max(view.shape[1], 420)
    panel = np.zeros((130, width, 3), np.uint8)
    lines = [
        f"{'ACTIVE' if state['active'] else 'PAUSE'}  mode={DETECT_MODE}",
        f"gap ratio={res['gap_ratio']:.2f} / {TRIGGER_RATIO_GAP:.2f}",
        f"obst ratio={res['obst_ratio']:.2f} / {TRIGGER_RATIO_OBST:.2f}  "
        f"road={'OK' if state['calibrated'] else 'press F5'}",
        f"edges={res['edge_ratio']:.2f}",
        f"JUMP_DELAY={state['delay']:.2f}  COOLDOWN={state['cooldown']:.2f}",
    ]
    for i, text in enumerate(lines):
        cv2.putText(panel, text, (8, 22 + i * 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
    canvas = np.zeros((view.shape[0] + panel.shape[0], width, 3), np.uint8)
    canvas[:view.shape[0], :view.shape[1]] = view
    canvas[view.shape[0]:] = panel
    return canvas


def select_roi():
    """Скриншот основного монитора и выбор прямоугольника мышкой."""
    import mss
    for i in range(3, 0, -1):
        print(f"Скриншот через {i}... переключитесь на игру")
        time.sleep(1)
    with mss.mss() as sct:
        monitor = sct.monitors[1]
        shot = np.array(sct.grab(monitor))[:, :, :3].copy()

    scale = min(1.0, 1280 / shot.shape[1], 720 / shot.shape[0])
    small = cv2.resize(shot, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    print("Выделите область ПЕРЕД персонажем и нажмите Enter (C - отмена).")
    x, y, w, h = cv2.selectROI("Select ROI", small, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        print("Область не выбрана.")
        return
    print("\nСкопируйте в начало файла:")
    print(f"ROI_TOP = {monitor['top'] + round(y / scale)}")
    print(f"ROI_LEFT = {monitor['left'] + round(x / scale)}")
    print(f"ROI_WIDTH = {round(w / scale)}")
    print(f"ROI_HEIGHT = {round(h / scale)}")


def run():
    import keyboard
    import mss
    import pydirectinput

    pydirectinput.PAUSE = 0        # по умолчанию 0.1 с после каждого вызова!

    commands = queue.Queue()       # хоткеи только кладут команды, выполняет главный цикл
    for key in ("f5", "f6", "f7", "f8", "f9", "f10", "f11"):
        keyboard.add_hotkey(key, commands.put, args=(key,))

    state = {"active": False, "delay": JUMP_DELAY, "cooldown": COOLDOWN,
             "calibrated": False}
    detector = Detector()
    roi = {"top": ROI_TOP, "left": ROI_LEFT, "width": ROI_WIDTH, "height": ROI_HEIGHT}
    w_down = False
    hits = 0
    jump_at = None                 # время запланированного прыжка
    last_jump = 0.0
    window = "Autopilot debug"
    window_placed = False

    def release_w():
        nonlocal w_down
        if w_down:
            pydirectinput.keyUp("w")
            w_down = False

    def jump():
        try:
            pydirectinput.keyDown("space")
            time.sleep(KEY_HOLD)
        finally:
            pydirectinput.keyUp("space")

    print("Готово. F5 - калибровка дороги, F6 - старт/пауза, F7 - выход.")
    try:
        with mss.mss() as sct:
            running = True
            while running:
                frame = np.array(sct.grab(roi))[:, :, :3].copy()   # BGRA -> BGR

                while not commands.empty():
                    key = commands.get()
                    if key == "f5":
                        ok = detector.calibrate(frame)
                        state["calibrated"] = detector.road_colors is not None
                        print("Дорога откалибрована" if ok else "Калибровка не удалась: мало дороги в ROI")
                    elif key == "f6":
                        state["active"] = not state["active"]
                        hits, jump_at = 0, None
                        if state["active"]:
                            if detector.road_colors is None:
                                state["calibrated"] = detector.calibrate(frame)
                            if AUTO_HOLD_W:
                                pydirectinput.keyDown("w")
                                w_down = True
                        else:
                            release_w()
                        print("СТАРТ" if state["active"] else "ПАУЗА")
                    elif key == "f7":
                        running = False
                    elif key in ("f8", "f9"):
                        step = -0.02 if key == "f8" else 0.02
                        state["delay"] = max(0.0, round(state["delay"] + step, 2))
                        print(f"JUMP_DELAY = {state['delay']:.2f}")
                    else:
                        step = -0.05 if key == "f10" else 0.05
                        state["cooldown"] = max(0.0, round(state["cooldown"] + step, 2))
                        print(f"COOLDOWN = {state['cooldown']:.2f}")
                if not running:
                    break

                res = detector.analyze(frame, DETECT_MODE)

                if state["active"]:
                    now = time.perf_counter()
                    hits = hits + 1 if (res["gap_hit"] or res["obst_hit"]) else 0
                    # Планируем прыжок без sleep, чтобы захват не замирал
                    if (hits >= CONFIRM_FRAMES and jump_at is None
                            and now - last_jump >= state["cooldown"]):
                        jump_at = now + state["delay"]
                    if jump_at is not None and now >= jump_at:
                        jump()
                        last_jump = time.perf_counter()
                        jump_at = None

                if DEBUG_MODE:
                    cv2.imshow(window, draw_debug(frame, res, state))
                    if not window_placed:
                        cv2.moveWindow(window, 10, 10)   # не должно перекрывать ROI
                        window_placed = True
                    cv2.waitKey(1)

                time.sleep(LOOP_SLEEP)
    finally:
        release_w()
        keyboard.unhook_all()
        cv2.destroyAllWindows()
        print("Выход.")


def main():
    parser = argparse.ArgumentParser(description="Учебный автопилот 3D-раннера")
    parser.add_argument("--select", action="store_true", help="выбрать ROI мышкой")
    args = parser.parse_args()
    if DETECT_MODE not in ("gap", "obstacle", "both"):
        sys.exit('DETECT_MODE должен быть "gap", "obstacle" или "both"')
    set_dpi_awareness()      # строго до захвата экрана
    if args.select:
        select_roi()
    else:
        run()


if __name__ == "__main__":
    main()
