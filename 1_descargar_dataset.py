"""Descarga el dataset 'breadversion3' (Roboflow Universe, CC BY 4.0) en formato YOLO.

Requiere una API key gratuita de Roboflow:
    $env:ROBOFLOW_API_KEY = "tu_key"
    python 1_descargar_dataset.py
"""
import os
from roboflow import Roboflow

rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
project = rf.workspace("lzy1223").project("breadversion3-rf7z3")
project.version(1).download("yolov11", location="data/bread", overwrite=True)
print("Dataset listo en data/bread")
