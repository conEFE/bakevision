# BakeVision – MVP

Prototipo del caso **BakeVision** (Panificadora Trigo Sur S.A.), desarrollado para la asignatura
*Aplicaciones de Inteligencia Artificial (TI2082)*. Un modelo **YOLOv11n** detecta defectos de horneado
en bandejas de pan que avanzan por una cinta; un **motor de reglas** emite una alerta prioritaria cuando
aparecen demasiadas piezas quemadas seguidas, y cada detección queda registrada para trazabilidad.

**Videos demo:**
- [`demo_bakevision_terminal.mp4`](demo_bakevision_terminal.mp4) (~1 min): la cinta junto a la salida del programa en una terminal (logs de inspección, active learning, motor de reglas y alerta).
- [`demo_bakevision.mp4`](demo_bakevision.mp4): versión con panel gráfico y resumen final.

![terminal](docs/demo_terminal.jpg)

| Producción normal | Alerta de sobrecocción |
|---|---|
| ![normal](docs/demo_normal.jpg) | ![alerta](docs/demo_alerta.jpg) |

> La demo es una **simulación**: fotos de test del dataset (no vistas durante el entrenamiento) se desplazan
> sobre una cinta y el modelo analiza cada cuadro. El orden de las fotos se definió solo con las etiquetas
> originales (primero sin quemados, luego con quemados, luego sin quemados) para simular un horno que se
> descalibra; las detecciones y la alerta son las que el modelo produce realmente.

## Qué cubre del informe

| Informe | En el MVP |
|---|---|
| Detección automática en línea (Área 1) | YOLOv11n, 4 clases: Quemado, Agrietado, Deforme, Relleno derramado |
| Priorización de alertas (Área 2) | Regla: ≥ 6 quemados en las últimas 4 bandejas → ALERTA |
| Trazabilidad por lote (Área 3) | `registro_inspeccion.csv` (hora, línea, lote, bandeja, clase, confianza) |
| Active Learning (confianza < 0,75) | Recortes guardados en `active_learning/` |
| Latencia < 35 ms | ~13 ms por cuadro (RTX 3050 Ti Laptop) |

## Resultados del modelo (set de test, 58 imágenes no vistas)

| mAP50 | Precisión | Recall |
|---|---|---|
| 0,93 | 0,92 | 0,86 |

Curvas y matriz de confusión en [`runs/detect/runs/bakevision/`](runs/detect/runs/bakevision/).

## Cómo ejecutarlo

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python -m pip install -r requirements.txt

$env:ROBOFLOW_API_KEY = "tu_api_key"          # cuenta gratuita en roboflow.com
.\.venv\Scripts\python 1_descargar_dataset.py  # -> data/bread
.\.venv\Scripts\python 2_entrenar.py           # opcional: los pesos ya vienen en runs/.../best.pt
.\.venv\Scripts\python 4_demo_cinta_simulada.py   # -> demo_bakevision.mp4
.\.venv\Scripts\python 5_demo_terminal.py         # -> demo_bakevision_terminal.mp4
.\.venv\Scripts\python 3_inferir_video.py --source tu_video.mp4   # cualquier video -> salida_tu_video.mp4
```

## Limitaciones

- Una sola etapa (YOLO detecta y clasifica); el informe propone YOLO + ResNet-18.
- El dataset no incluye las clases *Crudo* ni *Óptimo*, y es pequeño (106 fotos originales en valid/test).
- Entrenado con fotos estáticas de bandejas: en video real de planta el modelo detecta poco y comete falsos
  positivos (p. ej. confunde semillas con relleno). Esto justifica la Fase 1 del informe: capturar fotos
  propias de la línea para reentrenar.

## Créditos

- Dataset: [breadversion3](https://universe.roboflow.com/lzy1223/breadversion3-rf7z3) – Roboflow Universe, CC BY 4.0.
- Modelo: [Ultralytics YOLO11](https://docs.ultralytics.com/).
- Integrantes: Felipe Campos · Francisca Neira.
