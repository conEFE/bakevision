"""BakeVision MVP - demo estilo terminal (~1 minuto, sin portada).

Izquierda: cinta transportadora simulada con fotos de valid/test (no vistas al entrenar);
YOLOv11 analiza cada cuadro completo. Derecha: la salida del programa como si corriera en una
terminal (logs de inspección, active learning, motor de reglas y alertas).

El orden de las bandejas usa solo las etiquetas originales del dataset: fotos sin quemados ->
fotos con quemados (horno descalibrado) -> fotos sin quemados.

Uso:  python 5_demo_terminal.py [--out demo_bakevision_terminal.mp4]
"""
import argparse
import csv
import random
import re
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

W, H, FPS = 1280, 720, 30
BELT_W = 800
TRAY, GAP, SPEED = 480, 60, 6
TRAY_Y = (H - TRAY) // 2 + 10
INSPECT_X = BELT_W // 2
CONF, LOW_CONF = 0.35, 0.75

ES = {"burnt": "Quemado", "cracked": "Agrietado", "deformed": "Deforme", "filling_spill": "Relleno derramado"}
CORTO = {"burnt": "quemado", "cracked": "agrietado", "deformed": "deforme", "filling_spill": "relleno"}
COL = {"burnt": (239, 68, 68), "cracked": (249, 146, 60), "deformed": (234, 200, 70), "filling_spill": (168, 85, 247)}

# paleta de terminal
T_BG, T_FG, T_DIM = (12, 12, 14), (204, 204, 204), (110, 114, 120)
T_GREEN, T_YEL, T_RED, T_CYAN, T_BLUE = (80, 220, 120), (230, 200, 80), (255, 85, 85), (90, 200, 230), (120, 160, 255)


def mono(size, bold=False):
    for name in (("consolab.ttf" if bold else "consola.ttf"), "cour.ttf"):
        try:
            return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)
        except OSError:
            pass
    return ImageFont.load_default()


def sans(size, bold=False):
    try:
        return ImageFont.truetype(f"C:/Windows/Fonts/{'segoeuib' if bold else 'segoeui'}.ttf", size)
    except OSError:
        return ImageFont.load_default()


FM, FMB, FS, FSB = mono(13), mono(13, True), sans(14), sans(13, True)
LINE_H = 17


def load_story(data_dir, burnt_id, n_normal=13, n_burnt=5, seed=5):
    by_src = {}
    for split in ("test", "valid"):
        for p in sorted((data_dir / split / "images").glob("*.jpg")):
            key = re.split(r"_jpg\.rf|\.rf\.", p.name)[0]
            if key in by_src:
                continue
            lbl = p.parent.parent / "labels" / (p.stem + ".txt")
            cls = [int(l.split()[0]) for l in lbl.read_text().splitlines() if l.strip()]
            black = (cv2.imread(str(p)).sum(axis=2) < 30).mean()
            by_src[key] = (p, cls.count(burnt_id), black)
    rng = random.Random(seed)
    normal = [p for p, b, k in sorted(by_src.values(), key=lambda t: t[2]) if b == 0][:n_normal]
    burnt = [p for p, b, k in sorted(by_src.values(), key=lambda t: -t[1]) if b >= 2][:n_burnt]
    rng.shuffle(normal); rng.shuffle(burnt)
    half = n_normal // 2
    return normal[:half] + burnt + normal[half:]


def draw_belt(canvas, offset):
    belt = canvas[:, :BELT_W]
    belt[:] = (30, 31, 36)
    belt[70:H - 50] = (44, 46, 52)
    for x in range(-(offset % 80), BELT_W, 80):
        belt[70:H - 50, max(x, 0):max(x + 4, 0)] = (34, 35, 40)
    belt[58:70] = (118, 120, 128)
    belt[H - 50:H - 38] = (118, 120, 128)


class Terminal:
    """Buffer de líneas con colores por segmento; se dibuja como una terminal."""

    def __init__(self, x0, width, top, bottom):
        self.x0, self.top, self.bottom = x0, top, bottom
        self.cols = int((width - 24) / FM.getlength("M"))
        self.lines = deque(maxlen=200)

    def print(self, *segs, bg=None):
        """segs: (texto, color). Corta en varias líneas si no cabe."""
        line, n = [], 0
        for text, col in segs:
            while text:
                room = self.cols - n
                part, text = text[:room], text[room:]
                line.append((part, col)); n += len(part)
                if n >= self.cols and text:
                    self.lines.append((line, bg)); line, n = [("   ", T_FG)], 3
        self.lines.append((line, bg))

    def draw(self, d, cursor_on):
        rows = (self.bottom - self.top) // LINE_H
        visible = list(self.lines)[-(rows - 1):]
        y = self.top
        for segs, bg in visible:
            x = self.x0 + 12
            if bg:
                d.rectangle([self.x0 + 6, y - 1, W - 8, y + LINE_H - 2], fill=bg)
            for text, col in segs:
                d.text((x, y), text, font=FMB if bg else FM, fill=col)
                x += FM.getlength(text)
            y += LINE_H
        if cursor_on:
            d.rectangle([self.x0 + 12, y + 2, self.x0 + 20, y + 14], fill=T_FG)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/detect/runs/bakevision/weights/best.pt")
    ap.add_argument("--data", default="data/bread")
    ap.add_argument("--out", default="demo_bakevision_terminal.mp4")
    ap.add_argument("--ventana", type=int, default=4)
    ap.add_argument("--umbral", type=int, default=6)
    ap.add_argument("--lote", default="HAR-2312")
    args = ap.parse_args()

    model = YOLO(args.weights)
    names = [model.names[i] for i in range(len(model.names))]
    seq = load_story(Path(args.data), names.index("burnt"))
    trays = [cv2.cvtColor(cv2.resize(cv2.imread(str(p)), (TRAY, TRAY)), cv2.COLOR_BGR2RGB) for p in seq]
    print(f"{len(trays)} bandejas")

    al_dir = Path("active_learning"); al_dir.mkdir(exist_ok=True)
    csv_f = open("registro_inspeccion.csv", "w", newline="", encoding="utf-8")
    log = csv.writer(csv_f)
    log.writerow(["timestamp", "linea", "lote", "bandeja", "clase", "confianza", "x1", "y1", "x2", "y2"])

    import torch
    gpu = ("cuda:0 " + torch.cuda.get_device_name(0).replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
           if torch.cuda.is_available() else "cpu")
    model.predict(np.zeros((H, BELT_W, 3), np.uint8), imgsz=640, verbose=False)

    term = Terminal(BELT_W, W - BELT_W, 44, H - 34)
    t0 = datetime(2026, 12, 10, 6, 0, 0)
    ts = lambda fi: (t0 + timedelta(seconds=fi / FPS)).strftime("%H:%M:%S")
    boot = [  # (cuadro, segmentos)
        (0, [("$ ", T_GREEN), ("python inspeccion.py --linea L1 --lote " + args.lote, T_FG)]),
        (6, [("[06:00:00] ", T_DIM), ("INFO ", T_BLUE), ("cargando modelo best.pt (YOLOv11n, 4 clases)", T_FG)]),
        (12, [("[06:00:00] ", T_DIM), ("INFO ", T_BLUE), (f"dispositivo: {gpu}", T_FG)]),
        (18, [("[06:00:00] ", T_DIM), ("INFO ", T_BLUE), ("camara L1 conectada  1280x720 @ 30 fps", T_FG)]),
        (24, [("[06:00:00] ", T_DIM), ("INFO ", T_BLUE),
              (f"reglas: ventana={args.ventana} bandejas  umbral={args.umbral} quemados", T_FG)]),
        (30, [("[06:00:01] ", T_DIM), ("INFO ", T_BLUE), ("registro -> registro_inspeccion.csv", T_FG)]),
        (36, [("[06:00:01] ", T_DIM), ("INFO ", T_BLUE), ("inspeccion en curso. Ctrl+C para detener", T_GREEN)]),
    ]

    writer = imageio.get_writer(args.out, fps=FPS, codec="libx264", quality=8, macro_block_size=1)
    start_x = BELT_W + 20
    total_px = start_x + len(trays) * (TRAY + GAP) + 120
    totals = {n: 0 for n in names}
    window = deque(maxlen=args.ventana)
    registered = set()
    inspected, low_saved, alert_on, alerts = 0, 0, False, 0
    lats = []
    canvas = np.zeros((H, W, 3), np.uint8)

    for frame_i, offset in enumerate(range(0, total_px, SPEED)):
        for fi, segs in boot:
            if fi == frame_i:
                term.print(*segs)

        draw_belt(canvas, offset)
        xs = []
        for i, t in enumerate(trays):
            x = start_x + i * (TRAY + GAP) - offset
            xs.append(x)
            a, b = max(x, 0), min(x + TRAY, BELT_W)
            if b > a:
                canvas[TRAY_Y:TRAY_Y + TRAY, a:b] = t[:, a - x:b - x]

        belt_bgr = cv2.cvtColor(canvas[:, :BELT_W], cv2.COLOR_RGB2BGR)
        res = model.predict(belt_bgr, imgsz=640, conf=CONF, agnostic_nms=True, verbose=False)[0]
        lats.append(res.speed["inference"])
        dets = [(names[int(c)], float(s), b) for c, s, b in
                zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(), res.boxes.xyxy.tolist())]
        now = ts(frame_i)
        stamp = (f"[{now}] ", T_DIM)

        if frame_i > 40 and frame_i % 60 == 0:   # latido cada 2 s
            term.print(stamp, ("stat ", T_DIM),
                       (f"fps={FPS:.1f} inf={np.mean(lats[-30:]):4.1f}ms objetos={len(dets)}", T_DIM))

        for i, x in enumerate(xs):
            if i in registered or x + TRAY // 2 > INSPECT_X:
                continue
            registered.add(i)
            inspected += 1
            cnt = {n: 0 for n in names}
            al_files = []
            for cls, s, (bx1, by1, bx2, by2) in dets:
                if not (x <= (bx1 + bx2) / 2 <= x + TRAY):
                    continue
                cnt[cls] += 1
                totals[cls] += 1
                log.writerow([(t0 + timedelta(seconds=frame_i / FPS)).isoformat(timespec="seconds"), "L1",
                              args.lote, f"B{i + 1:03d}", ES[cls], f"{s:.3f}", int(bx1), int(by1), int(bx2), int(by2)])
                if s < LOW_CONF:
                    crop = belt_bgr[int(by1):int(by2), int(bx1):int(bx2)]
                    if crop.size:
                        low_saved += 1
                        fn = f"B{i + 1:03d}_{cls}_{s:.2f}.jpg"
                        cv2.imwrite(str(al_dir / fn), crop)
                        al_files.append(fn)
            nq, ntot = cnt["burnt"], sum(cnt.values())
            col = T_RED if nq else (T_YEL if ntot else T_GREEN)
            verdict = f"{ntot} defectos ({nq} quemados)" if nq else (f"{ntot} defectos menores" if ntot else "OK")
            term.print(stamp, ("INSP ", T_CYAN), (f"B{i + 1:03d} ", T_FG), (verdict, col))
            term.print(("           ", T_FG), ("  ".join(f"{CORTO[n]}={cnt[n]}" for n in names), T_DIM))
            if al_files:
                term.print(stamp, ("AL   ", T_BLUE), (f"{len(al_files)} recortes conf<{LOW_CONF} -> active_learning/", T_DIM))
            window.append(nq)
            val = sum(window)
            new_alert = val >= args.umbral
            term.print(stamp, ("RULE ", T_DIM), (f"quemados ultimas {len(window)} bandejas = {val} / umbral {args.umbral}",
                                                  T_RED if new_alert else T_DIM))
            if new_alert and not alert_on:
                alerts += 1
                log.writerow([(t0 + timedelta(seconds=frame_i / FPS)).isoformat(timespec="seconds"), "L1",
                              args.lote, f"B{i + 1:03d}", "ALERTA_SOBRECOCCION", "", "", "", "", ""])
                term.print((f"[{now}] ALERTA PRIORITARIA: posible sobrecoccion Horno 1", (255, 255, 255)), bg=(170, 30, 40))
                term.print((f"           -> notificado panel maestro hornero (L1)", (255, 255, 255)), bg=(170, 30, 40))
            elif alert_on and new_alert:
                term.print(stamp, ("WARN ", T_RED), ("alerta activa: revisar temperatura y velocidad", T_RED))
            elif alert_on and not new_alert:
                term.print(stamp, ("OK   ", T_GREEN), ("Horno 1 normalizado, alerta cerrada", T_GREEN))
            alert_on = new_alert

        # ---- dibujo: cinta ----
        img = Image.fromarray(canvas)
        d = ImageDraw.Draw(img)
        for cls, s, (bx1, by1, bx2, by2) in dets:
            c = COL[cls]
            d.rectangle([bx1, by1, bx2, by2], outline=c, width=3)
            lab = f"{ES[cls]} {s:.2f}"
            tw = d.textlength(lab, font=FSB)
            ly = by1 - 18 if by1 - 18 > 70 else by1 + 1
            d.rectangle([bx1, ly, bx1 + tw + 8, ly + 17], fill=c)
            d.text((bx1 + 4, ly), lab, font=FSB, fill=(15, 15, 20))
        for y in range(72, H - 52, 18):
            d.line([INSPECT_X, y, INSPECT_X, y + 9], fill=(56, 189, 248), width=2)
        d.text((INSPECT_X, 30), "CÁMARA L1 · línea de inspección", font=FSB, fill=(56, 189, 248), anchor="mm")
        d.text((12, 22), now, font=FS, fill=(170, 172, 182), anchor="lm")

        # ---- dibujo: terminal ----
        d.rectangle([BELT_W, 0, W, H], fill=T_BG)
        d.rectangle([BELT_W, 0, W, 28], fill=(36, 37, 42))
        for k, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
            d.ellipse([BELT_W + 12 + k * 18, 9, BELT_W + 23 + k * 18, 20], fill=c)
        d.text((BELT_W + (W - BELT_W) // 2 + 20, 14), "bakevision@edge-l1: ~/bakevision", font=FM,
               fill=(170, 172, 180), anchor="mm")
        term.draw(d, (frame_i // 15) % 2 == 0)

        # barra de estado (estilo tmux)
        sb_col = (170, 30, 40) if alert_on else (30, 90, 60)
        d.rectangle([BELT_W, H - 26, W, H], fill=sb_col)
        estado = "ALERTA" if alert_on else "NORMAL"
        sb = (f" L1 | {estado} | bandejas {inspected} | Q{totals['burnt']} A{totals['cracked']} "
              f"D{totals['deformed']} R{totals['filling_spill']} | {np.mean(lats[-30:]):.0f} ms")
        d.text((BELT_W + 6, H - 13), sb, font=FMB, fill=(255, 255, 255), anchor="lm")
        writer.append_data(np.array(img))

    writer.close(); csv_f.close()
    print(f"Video: {args.out} | {frame_i / FPS:.1f} s | bandejas {inspected} | alertas {alerts} | {totals} | "
          f"AL {low_saved} | lat {np.mean(lats):.1f} ms")


if __name__ == "__main__":
    main()
