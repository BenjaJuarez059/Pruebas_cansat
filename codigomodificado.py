"""Detección de personas pequeñas en imágenes cenitales.

Usa inferencia por teselas solapadas para que cada persona ocupe más píxeles
durante la predicción. Las cajas repetidas entre teselas se fusionan al final.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO


PERSONA = 0


def posiciones(longitud: int, tamano: int, paso: int) -> list[int]:
    if longitud <= tamano:
        return [0]
    valores = list(range(0, longitud - tamano + 1, paso))
    ultimo = longitud - tamano
    if valores[-1] != ultimo:
        valores.append(ultimo)
    return valores


def iou(caja_a: np.ndarray, caja_b: np.ndarray) -> float:
    izquierda = max(caja_a[0], caja_b[0])
    arriba = max(caja_a[1], caja_b[1])
    derecha = min(caja_a[2], caja_b[2])
    abajo = min(caja_a[3], caja_b[3])
    inter = max(0.0, derecha - izquierda) * max(0.0, abajo - arriba)
    area_a = max(0.0, caja_a[2] - caja_a[0]) * max(0.0, caja_a[3] - caja_a[1])
    area_b = max(0.0, caja_b[2] - caja_b[0]) * max(0.0, caja_b[3] - caja_b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def suprimir_cajas(cajas: list[np.ndarray], confianza: list[float], umbral: float) -> list[int]:
    """NMS con criterio de IoU; conserva la caja de mayor confianza."""
    orden = sorted(range(len(cajas)), key=lambda i: confianza[i], reverse=True)
    conservadas: list[int] = []
    while orden:
        actual = orden.pop(0)
        conservadas.append(actual)
        orden = [i for i in orden if iou(cajas[actual], cajas[i]) < umbral]
    return conservadas


def fusionar_detecciones(cuerpos: list[dict[str, float]], cabezas: list[dict[str, float]]) -> list[dict[str, float]]:
    """Añade cabezas que no están dentro de una detección de cuerpo.

    La caja del cuerpo se conserva cuando ambas detecciones corresponden a la
    misma persona. Una cabeza aislada se mantiene como detección válida.
    """
    resultado = list(cuerpos)
    for cabeza in cabezas:
        cx = (cabeza["x1"] + cabeza["x2"]) / 2
        cy = (cabeza["y1"] + cabeza["y2"]) / 2
        coincide = False
        for cuerpo in cuerpos:
            ancho = cuerpo["x2"] - cuerpo["x1"]
            alto = cuerpo["y2"] - cuerpo["y1"]
            margen_x = max(ancho * 0.20, 3.0)
            margen_y = max(alto * 0.20, 3.0)
            if (cuerpo["x1"] - margen_x <= cx <= cuerpo["x2"] + margen_x
                    and cuerpo["y1"] - margen_y <= cy <= cuerpo["y2"] + margen_y):
                coincide = True
                break
        if not coincide:
            resultado.append(cabeza)
    return resultado


def detectar(modelo: YOLO, imagen: Image.Image, tamano_tesela: int, solapamiento: float,
             imgsz: int, conf: float, iou_nms: float) -> list[dict[str, float]]:
    ancho, alto = imagen.size
    paso = max(1, int(tamano_tesela * (1.0 - solapamiento)))
    cajas: list[np.ndarray] = []
    confianzas: list[float] = []

    for y in posiciones(alto, tamano_tesela, paso):
        for x in posiciones(ancho, tamano_tesela, paso):
            derecha = min(ancho, x + tamano_tesela)
            abajo = min(alto, y + tamano_tesela)
            tesela = imagen.crop((x, y, derecha, abajo))
            resultado = modelo.predict(
                source=np.asarray(tesela),
                imgsz=imgsz,
                conf=conf,
                iou=0.45,
                classes=[PERSONA],
                max_det=2000,
                agnostic_nms=False,
                verbose=False,
            )[0]
            if resultado.boxes is None:
                continue
            for xyxy, score in zip(resultado.boxes.xyxy.cpu().numpy(), resultado.boxes.conf.cpu().numpy()):
                caja = xyxy.astype(float)
                caja[[0, 2]] += x
                caja[[1, 3]] += y
                cajas.append(caja)
                confianzas.append(float(score))

    indices = suprimir_cajas(cajas, confianzas, iou_nms)
    return [
        {"x1": float(cajas[i][0]), "y1": float(cajas[i][1]),
         "x2": float(cajas[i][2]), "y2": float(cajas[i][3]), "conf": confianzas[i]}
        for i in indices
    ]


def dibujar(imagen: Image.Image, detecciones: list[dict[str, float]], destino: Path) -> None:
    salida = imagen.copy()
    dibujo = ImageDraw.Draw(salida)
    for d in detecciones:
        caja = (int(d["x1"]), int(d["y1"]), int(d["x2"]), int(d["y2"]))
        color = "lime" if d["conf"] >= 0.35 else "yellow"
        dibujo.rectangle(caja, outline=color, width=max(2, round(min(imagen.size) / 400)))
    salida.save(destino, quality=95)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--imagenes", type=Path, required=True)
    parser.add_argument("--modelo", type=Path, required=True)
    parser.add_argument("--modelo-cabezas", type=Path, default=None)
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--tesela", type=int, default=512)
    parser.add_argument("--solapamiento", type=float, default=0.30)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.08)
    parser.add_argument("--iou-nms", type=float, default=0.45)
    args = parser.parse_args()

    if not args.modelo.is_file():
        raise FileNotFoundError(f"No existe el modelo: {args.modelo}")
    if not args.imagenes.is_dir():
        raise FileNotFoundError(f"No existe la carpeta: {args.imagenes}")

    imagenes = sorted(p for p in args.imagenes.iterdir()
                      if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not imagenes:
        raise RuntimeError("No se encontraron imágenes.")

    args.salida.mkdir(parents=True, exist_ok=True)
    modelo = YOLO(str(args.modelo))
    modelo_cabezas = None
    if args.modelo_cabezas is not None:
        if not args.modelo_cabezas.is_file():
            raise FileNotFoundError(f"No existe el modelo de cabezas: {args.modelo_cabezas}")
        modelo_cabezas = YOLO(str(args.modelo_cabezas))
    total = 0
    for numero, ruta in enumerate(imagenes, 1):
        with Image.open(ruta) as abierta:
            imagen = abierta.convert("RGB")
        detecciones = detectar(modelo, imagen, args.tesela, args.solapamiento,
                               args.imgsz, args.conf, args.iou_nms)
        if modelo_cabezas is not None:
            detecciones_cabezas = detectar(
                modelo_cabezas, imagen, min(args.tesela, 384), args.solapamiento,
                args.imgsz, max(args.conf, 0.12), args.iou_nms,
            )
            detecciones = fusionar_detecciones(detecciones, detecciones_cabezas)
        destino = args.salida / f"{numero:02d}_{ruta.stem}.jpg"
        dibujar(imagen, detecciones, destino)
        total += len(detecciones)
        print(f"{ruta.name}: {len(detecciones)} persona(s) -> {destino}")
    print(f"Total: {total} persona(s)")


if __name__ == "__main__":
    main()
