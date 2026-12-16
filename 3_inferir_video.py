"""BakeVision MVP - inferencia sobre un video nuevo (cinta transportadora).

Para cada cuadro: YOLOv11 detecta defectos y ByteTrack les asigna un ID, así cada pieza
se cuenta UNA sola vez aunque aparezca en muchos cuadros. Encima de eso:
  * registro_inspeccion.csv -> trazabilidad (hora, línea, lote, ID pieza, clase, confianza)
  * motor de reglas -> ALERTA si en los últimos N segundos aparecen >= umbral piezas quemadas
  * active_learning/ -> recortes con confianza < 0.75 para revisar y re-etiquetar

Uso:
  python 3_inferir_video.py --source videos/cinta.mp4
  python 3_inferir_video.py --source videos/cinta.mp4 --conf 0.25 --umbral 3 --ventana 10
"""
import argparse
import csv
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

W, H = 1280, 720
VID_W = 880                  # zona del video; el resto es el panel
LOW_CONF = 0.75

ES = {"burnt": "Quemado", "cracked": "Agrietado", "deformed": "Deforme",
      "filling_spill": "Relleno derramado", "undercooked": "Crudo"}
COL = {"burnt": (230, 57, 70), "cracked": (244, 162, 97), "deformed": (233, 196, 106),
       "filling_spill": (157, 78, 221), "undercooked": (69, 123, 157)}


def font(size, bold=False):
    try:
        return ImageFont.truetype(f"C:/Windows/Fonts/{'segoeuib' if bold else 'segoeui'}.ttf", size)
    except OSError:
        return ImageFont.load_default()


F_TITLE, F_H, F_B, F_S = font(34, True), font(20, True), font(18), font(15)


def letterbox(frame, w, h):
    fh, fw = frame.shape[:2]
    s = min(w / fw, h / fh)
    nw, nh = int(fw * s), int(fh * s)
    out = np.full((h, w, 3), 18, np.uint8)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(frame, (nw, nh))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video de entrada")
    ap.add_argument("--weights", default="runs/detect/runs/bakevision/weights/best.pt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--ventana", type=float, default=10, help="segundos de la ventana del motor de reglas")
    ap.add_argument("--umbral", type=int, default=3, help="piezas quemadas en la ventana que disparan alerta")
    ap.add_argument("--linea", default="L1")
    ap.add_argument("--lote", default="HAR-2312")
    args = ap.parse_args()

    src = Path(args.source)
    out = Path(args.out or f"salida_{src.stem}.mp4")
    model = YOLO(args.weights)
    names = [model.names[i] for i in range(len(model.names))]

    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    al_dir = Path("active_learning")
    al_dir.mkdir(exist_ok=True)
    csv_f = open("registro_inspeccion.csv", "w", newline="", encoding="utf-8")
    log = csv.writer(csv_f)
    log.writerow(["timestamp", "linea", "lote", "id_pieza", "clase", "confianza"])

    writer = imageio.get_writer(str(out), fps=fps, codec="libx264", quality=8, macro_block_size=1)
    t0 = datetime.now().replace(microsecond=0)
    totals = {n: 0 for n in names}
    seen = set()
    burnt_times = deque()
    lat_hist = deque(maxlen=15)
    alert_on, alerts, low_saved, i = False, 0, 0, 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        view = letterbox(frame, VID_W, H)          # lo que "ve" la cámara
        res = model.track(view, persist=True, conf=args.conf, imgsz=640,
                          tracker="bytetrack.yaml", verbose=False)[0]
        lat_hist.append(res.speed["inference"])
        t_sec = i / fps
        now = t0 + timedelta(seconds=t_sec)

        boxes = res.boxes
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        dets = list(zip(ids, boxes.cls.int().tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()))

        # ---- registrar piezas nuevas (una vez por ID) ----
        for tid, c, s, (x1, y1, x2, y2) in dets:
            if tid is None or tid in seen:
                continue
            seen.add(tid)
            cls = names[c]
            totals[cls] += 1
            log.writerow([now.isoformat(timespec="seconds"), args.linea, args.lote, tid, ES.get(cls, cls), f"{s:.3f}"])
            if cls == "burnt":
                burnt_times.append(t_sec)
            if s < LOW_CONF:
                crop = view[int(y1):int(y2), int(x1):int(x2)]
                if crop.size:
                    low_saved += 1
                    cv2.imwrite(str(al_dir / f"{src.stem}_id{tid}_{cls}_{s:.2f}.jpg"), crop)

        # ---- motor de reglas (ventana deslizante en segundos) ----
        while burnt_times and t_sec - burnt_times[0] > args.ventana:
            burnt_times.popleft()
        val = len(burnt_times)
        new_alert = val >= args.umbral
        if new_alert and not alert_on:
            alerts += 1
            log.writerow([now.isoformat(timespec="seconds"), args.linea, args.lote, "", "ALERTA_SOBRECOCCION", ""])
        alert_on = new_alert

        # ---- dibujo ----
        canvas = np.full((H, W, 3), 18, np.uint8)
        canvas[:, :VID_W] = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(canvas)
        d = ImageDraw.Draw(img)
        for tid, c, s, (x1, y1, x2, y2) in dets:
            cls = names[c]
            col = COL.get(cls, (255, 255, 255))
            d.rectangle([x1, y1, x2, y2], outline=col, width=3)
            label = f"{ES.get(cls, cls)} {s:.2f}" + (f" #{tid}" if tid is not None else "")
            tw = d.textlength(label, font=F_S)
            d.rectangle([x1, y1 - 20, x1 + tw + 8, y1], fill=col)
            d.text((x1 + 4, y1 - 19), label, font=F_S, fill=(255, 255, 255) if cls == "filling_spill" else (0, 0, 0))
        d.text((12, 10), f"CÁMARA {args.linea} · {now.strftime('%H:%M:%S')}", font=F_S, fill=(0, 200, 255))

        px = VID_W
        d.rectangle([px, 0, W, H], fill=(24, 26, 33))
        y = 22
        d.text((px + 24, y), "BakeVision", font=F_TITLE, fill=(255, 255, 255)); y += 48
        d.text((px + 24, y), f"Línea {args.linea[-1]} · Lote {args.lote}", font=F_S, fill=(160, 160, 170)); y += 34
        lat = sum(lat_hist) / len(lat_hist)
        d.text((px + 24, y), f"Inferencia YOLOv11n: {lat:4.1f} ms/cuadro", font=F_B,
               fill=(120, 220, 140) if lat < 35 else (240, 200, 90)); y += 28
        d.text((px + 24, y), f"Piezas con defecto: {len(seen)}", font=F_B, fill=(230, 230, 235)); y += 44

        d.text((px + 24, y), "Defectos detectados (únicos)", font=F_H, fill=(255, 255, 255)); y += 32
        for n in names:
            d.rectangle([px + 26, y + 5, px + 40, y + 19], fill=COL.get(n, (200, 200, 200)))
            d.text((px + 50, y), ES.get(n, n), font=F_B, fill=(220, 220, 225))
            d.text((W - 30, y), str(totals[n]), font=F_B, fill=(255, 255, 255), anchor="ra")
            y += 28
        y += 18

        d.text((px + 24, y), f"Motor de reglas: quemados últimos {args.ventana:g} s", font=F_S, fill=(200, 200, 210)); y += 26
        bw = W - px - 48
        d.rounded_rectangle([px + 24, y, px + 24 + bw, y + 18], 6, fill=(50, 52, 62))
        fw = int(bw * min(val / (args.umbral * 1.5), 1))
        if fw > 0:
            d.rounded_rectangle([px + 24, y, px + 24 + fw, y + 18], 6,
                                fill=(230, 57, 70) if alert_on else (120, 200, 140))
        ux = px + 24 + int(bw / 1.5)
        d.line([ux, y - 4, ux, y + 22], fill=(255, 255, 255), width=2)
        y += 26
        d.text((px + 24, y), f"{val} detectados · umbral {args.umbral}", font=F_S, fill=(170, 170, 180)); y += 36

        if alert_on:
            blink = (i // 10) % 2 == 0
            d.rounded_rectangle([px + 20, y, W - 20, y + 104], 10, fill=(200, 30, 45) if blink else (140, 20, 30))
            d.text((px + 36, y + 10), "ALERTA PRIORITARIA", font=F_H, fill=(255, 255, 255))
            d.text((px + 36, y + 40), "Posible sobrecocción en horno.", font=F_B, fill=(255, 235, 235))
            d.text((px + 36, y + 66), "Revisar temperatura y velocidad.", font=F_B, fill=(255, 235, 235))
        else:
            d.rounded_rectangle([px + 20, y, W - 20, y + 104], 10, fill=(30, 90, 55))
            d.text((px + 36, y + 10), "ESTADO: NORMAL", font=F_H, fill=(255, 255, 255))
            d.text((px + 36, y + 40), "Producción dentro de parámetros.", font=F_B, fill=(220, 245, 225))

        d.text((px + 24, H - 70), "Registro → registro_inspeccion.csv", font=F_S, fill=(140, 140, 150))
        d.text((px + 24, H - 46), f"Baja confianza (<{LOW_CONF}) → active_learning/: {low_saved}",
               font=F_S, fill=(140, 140, 150))
        writer.append_data(np.array(img))

        i += 1
        if i % 100 == 0:
            print(f"  {i}/{n_frames} cuadros")

    cap.release()
    writer.close()
    csv_f.close()
    print(f"Listo: {out} | piezas: {len(seen)} | alertas: {alerts} | {totals} | active learning: {low_saved}")


if __name__ == "__main__":
    main()
