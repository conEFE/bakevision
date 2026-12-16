"""BakeVision MVP - demo con cinta transportadora simulada.

Fotos de valid/test (que el modelo NO vio al entrenar) se desplazan como si fueran bandejas
sobre una cinta. YOLOv11 analiza CADA cuadro completo, tal como lo haría la cámara de la línea.

El orden de las bandejas usa solo las etiquetas originales del dataset (no lo que predice el
modelo): primero fotos sin pan quemado, luego fotos con pan quemado (simula que el horno se
descalibra) y de nuevo fotos sin quemados.

  * cada bandeja se registra al cruzar la línea de inspección -> registro_inspeccion.csv
  * motor de reglas: >= umbral quemados en las últimas N bandejas -> ALERTA
  * detecciones con confianza < 0.75 -> active_learning/

Uso:  python 4_demo_cinta_simulada.py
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
BELT_W = 860
TRAY, GAP, SPEED = 500, 60, 6
TRAY_Y = (H - TRAY) // 2 + 10
INSPECT_X = BELT_W // 2
CONF, LOW_CONF = 0.35, 0.75

ES = {"burnt": "Quemado", "cracked": "Agrietado", "deformed": "Deforme",
      "filling_spill": "Relleno derramado", "undercooked": "Crudo"}
COL = {"burnt": (239, 68, 68), "cracked": (249, 146, 60), "deformed": (234, 200, 70),
       "filling_spill": (168, 85, 247), "undercooked": (59, 130, 246)}


def font(size, bold=False):
    try:
        return ImageFont.truetype(f"C:/Windows/Fonts/{'segoeuib' if bold else 'segoeui'}.ttf", size)
    except OSError:
        return ImageFont.load_default()


F_TITLE, F_H, F_B, F_S, F_SB = font(32, True), font(18, True), font(17), font(14), font(13, True)


def load_story(data_dir, burnt_id, seed=3):
    """Una foto por imagen original; orden según etiquetas reales: normal -> quemados -> normal."""
    by_src = {}
    for split in ("test", "valid"):
        for p in sorted((data_dir / split / "images").glob("*.jpg")):
            key = re.split(r"_jpg\.rf|\.rf\.", p.name)[0]
            if key in by_src:
                continue
            lbl = p.parent.parent / "labels" / (p.stem + ".txt")
            cls = [int(l.split()[0]) for l in lbl.read_text().splitlines() if l.strip()]
            img = cv2.imread(str(p))
            black = (img.sum(axis=2) < 30).mean()          # bordes negros por rotación
            by_src[key] = (p, cls.count(burnt_id), black)
    rng = random.Random(seed)
    normal = [p for p, b, k in by_src.values() if b == 0 and k < 0.06]
    burnt = [p for p, b, k in sorted(by_src.values(), key=lambda t: -t[1]) if b >= 2][:4]
    rng.shuffle(normal)
    return normal[:5] + burnt + normal[5:9]


def draw_belt(canvas, offset):
    belt = canvas[:, :BELT_W]
    belt[:] = (30, 31, 36)
    belt[70:H - 50] = (44, 46, 52)
    for x in range(-(offset % 80), BELT_W, 80):            # listones que avanzan con la cinta
        belt[70:H - 50, max(x, 0):max(x + 4, 0)] = (34, 35, 40)
    belt[58:70] = (118, 120, 128)                          # rieles
    belt[H - 50:H - 38] = (118, 120, 128)


def card(lines):
    img = Image.new("RGB", (W, H), (16, 17, 23))
    d = ImageDraw.Draw(img)
    for text, f, col, y in lines:
        d.text((W // 2, y), text, font=f, fill=col, anchor="mm")
    return np.array(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/detect/runs/bakevision/weights/best.pt")
    ap.add_argument("--data", default="data/bread")
    ap.add_argument("--out", default="demo_bakevision.mp4")
    ap.add_argument("--ventana", type=int, default=4, help="bandejas en la ventana del motor de reglas")
    ap.add_argument("--umbral", type=int, default=6, help="quemados en la ventana que disparan alerta")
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

    model.predict(np.zeros((H, BELT_W, 3), np.uint8), imgsz=640, verbose=False)  # warm-up

    writer = imageio.get_writer(args.out, fps=FPS, codec="libx264", quality=8, macro_block_size=1)
    intro = card([("BakeVision · Prototipo MVP", F_TITLE, (255, 255, 255), H // 2 - 50),
                  ("Detección de defectos de horneado con YOLOv11", F_H, (205, 208, 218), H // 2),
                  ("Simulación: fotos de prueba (no vistas en el entrenamiento) avanzando sobre una cinta",
                   F_B, (150, 154, 166), H // 2 + 40),
                  ("Dataset breadversion3 · Roboflow Universe · CC BY 4.0", F_S, (110, 114, 126), H - 40)])
    for _ in range(int(3 * FPS)):
        writer.append_data(intro)

    start_x = BELT_W + 20
    total_px = start_x + len(trays) * (TRAY + GAP) + 40
    t0 = datetime(2026, 12, 10, 6, 0, 0)
    totals = {n: 0 for n in names}
    window = deque(maxlen=args.ventana)
    registered = set()
    inspected, low_saved, alert_on, alerts = 0, 0, False, 0
    lats = []
    canvas = np.zeros((H, W, 3), np.uint8)

    for frame_i, offset in enumerate(range(0, total_px, SPEED)):
        draw_belt(canvas, offset)
        xs = []
        for i, t in enumerate(trays):
            x = start_x + i * (TRAY + GAP) - offset
            xs.append(x)
            x0, x1 = max(x, 0), min(x + TRAY, BELT_W)
            if x1 > x0:
                canvas[TRAY_Y:TRAY_Y + TRAY, x0:x1] = t[:, x0 - x:x1 - x]

        # ---- inferencia en vivo sobre el cuadro completo de la cámara ----
        belt_bgr = cv2.cvtColor(canvas[:, :BELT_W], cv2.COLOR_RGB2BGR)
        res = model.predict(belt_bgr, imgsz=640, conf=CONF, agnostic_nms=True, verbose=False)[0]
        lats.append(res.speed["inference"])
        dets = [(names[int(c)], float(s), b) for c, s, b in
                zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(), res.boxes.xyxy.tolist())]

        # ---- registro de cada bandeja al cruzar la línea de inspección ----
        now = t0 + timedelta(seconds=frame_i / FPS * 6)
        for i, x in enumerate(xs):
            if i in registered or x + TRAY // 2 > INSPECT_X:
                continue
            registered.add(i)
            inspected += 1
            burnt = 0
            for cls, s, (bx1, by1, bx2, by2) in dets:
                if not (x <= (bx1 + bx2) / 2 <= x + TRAY):
                    continue
                totals[cls] += 1
                burnt += cls == "burnt"
                log.writerow([now.isoformat(timespec="seconds"), "L1", args.lote, f"B{i + 1:03d}", ES[cls],
                              f"{s:.3f}", int(bx1), int(by1), int(bx2), int(by2)])
                if s < LOW_CONF:
                    crop = belt_bgr[int(by1):int(by2), int(bx1):int(bx2)]
                    if crop.size:
                        low_saved += 1
                        cv2.imwrite(str(al_dir / f"B{i + 1:03d}_{cls}_{s:.2f}_{low_saved}.jpg"), crop)
            window.append(burnt)
            new_alert = sum(window) >= args.umbral
            if new_alert and not alert_on:
                alerts += 1
                log.writerow([now.isoformat(timespec="seconds"), "L1", args.lote, f"B{i + 1:03d}",
                              "ALERTA_SOBRECOCCION", "", "", "", "", ""])
            alert_on = new_alert

        # ---- dibujo ----
        img = Image.fromarray(canvas)
        d = ImageDraw.Draw(img)
        for cls, s, (bx1, by1, bx2, by2) in dets:
            c = COL[cls]
            d.rectangle([bx1, by1, bx2, by2], outline=c, width=3)
            lab = f"{ES[cls]} {s:.2f}"
            tw = d.textlength(lab, font=F_SB)
            ly = by1 - 18 if by1 - 18 > 70 else by1 + 1
            d.rectangle([bx1, ly, bx1 + tw + 8, ly + 17], fill=c)
            d.text((bx1 + 4, ly), lab, font=F_SB, fill=(15, 15, 20))
        for y in range(72, H - 52, 18):
            d.line([INSPECT_X, y, INSPECT_X, y + 9], fill=(56, 189, 248), width=2)
        d.text((INSPECT_X, 36), "LÍNEA DE INSPECCIÓN · CÁMARA L1", font=F_SB, fill=(56, 189, 248), anchor="mm")
        d.text((12, 10), now.strftime("%H:%M:%S"), font=F_S, fill=(170, 172, 182))
        d.text((12, H - 26), "Simulación · fotos de test no vistas en el entrenamiento", font=F_S, fill=(120, 124, 136))

        px = BELT_W
        d.rectangle([px, 0, W, H], fill=(22, 24, 31))
        x0, x1 = px + 24, W - 24
        y = 22
        d.text((x0, y), "BakeVision", font=F_TITLE, fill=(255, 255, 255)); y += 46
        d.text((x0, y), f"Línea 1 · Horno 1 · Lote {args.lote}", font=F_S, fill=(150, 154, 166)); y += 36
        lat = float(np.mean(lats[-15:]))
        d.text((x0, y), "Inferencia YOLOv11n", font=F_B, fill=(210, 212, 220))
        d.text((x1, y), f"{lat:.0f} ms/cuadro", font=F_B, fill=(110, 220, 140) if lat < 35 else (240, 200, 90), anchor="ra"); y += 28
        d.text((x0, y), "Bandejas inspeccionadas", font=F_B, fill=(210, 212, 220))
        d.text((x1, y), str(inspected), font=F_B, fill=(255, 255, 255), anchor="ra"); y += 46

        d.text((x0, y), "Defectos detectados", font=F_H, fill=(255, 255, 255)); y += 32
        for n in names:
            d.rectangle([x0 + 2, y + 5, x0 + 15, y + 18], fill=COL[n])
            d.text((x0 + 26, y), ES[n], font=F_B, fill=(215, 217, 225))
            d.text((x1, y), str(totals[n]), font=F_B, fill=(255, 255, 255), anchor="ra")
            y += 29
        y += 22

        val = sum(window)
        d.text((x0, y), f"Motor de reglas · últimas {args.ventana} bandejas", font=F_H, fill=(255, 255, 255)); y += 30
        bw = x1 - x0
        d.rounded_rectangle([x0, y, x1, y + 16], 6, fill=(48, 51, 62))
        fw = int(bw * min(val / (args.umbral * 1.5), 1))
        if fw > 6:
            d.rounded_rectangle([x0, y, x0 + fw, y + 16], 6, fill=(239, 68, 68) if alert_on else (110, 200, 140))
        ux = x0 + int(bw / 1.5)
        d.line([ux, y - 4, ux, y + 20], fill=(255, 255, 255), width=2)
        y += 24
        d.text((x0, y), f"{val} quemados · umbral {args.umbral}", font=F_S, fill=(170, 172, 182)); y += 34

        if alert_on:
            c = (205, 35, 48) if (frame_i // 12) % 2 == 0 else (150, 25, 35)
            d.rounded_rectangle([x0 - 4, y, x1 + 4, y + 96], 10, fill=c)
            d.text((x0 + 12, y + 10), "ALERTA PRIORITARIA", font=F_H, fill=(255, 255, 255))
            d.text((x0 + 12, y + 38), "Posible sobrecocción en Horno 1.", font=F_B, fill=(255, 232, 232))
            d.text((x0 + 12, y + 62), "Revisar temperatura y velocidad.", font=F_S, fill=(255, 220, 220))
        else:
            d.rounded_rectangle([x0 - 4, y, x1 + 4, y + 96], 10, fill=(26, 84, 56))
            d.text((x0 + 12, y + 10), "ESTADO: NORMAL", font=F_H, fill=(255, 255, 255))
            d.text((x0 + 12, y + 38), "Producción dentro de parámetros.", font=F_B, fill=(210, 242, 222))

        d.text((x0, H - 62), "Registro → registro_inspeccion.csv", font=F_S, fill=(130, 134, 146))
        d.text((x0, H - 40), f"Confianza < {LOW_CONF} → active_learning/: {low_saved}", font=F_S, fill=(130, 134, 146))
        writer.append_data(np.array(img))

    resumen = card([("Resumen de la simulación", F_TITLE, (255, 255, 255), H // 2 - 70),
                    (f"{inspected} bandejas · " + " · ".join(f"{ES[n]}: {totals[n]}" for n in names),
                     F_B, (205, 208, 218), H // 2 - 15),
                    (f"{alerts} alerta(s) de sobrecocción · {np.mean(lats):.0f} ms promedio por cuadro (meta < 35 ms)",
                     F_B, (205, 208, 218), H // 2 + 20),
                    ("Limitaciones: dataset pequeño (sin clases Crudo ni Óptimo) y fotos estáticas, no video real de planta",
                     F_S, (130, 134, 146), H // 2 + 70)])
    for _ in range(int(4 * FPS)):
        writer.append_data(resumen)

    writer.close(); csv_f.close()
    print(f"Video: {args.out} | bandejas {inspected} | alertas {alerts} | {totals} | AL {low_saved} | "
          f"lat {np.mean(lats):.1f} ms")


if __name__ == "__main__":
    main()
