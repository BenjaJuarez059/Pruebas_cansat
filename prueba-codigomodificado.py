from pathlib import Path

import cv2
import numpy as np

from ultralytics import YOLO


# ============================================================
# CONFIGURACIÓN
# ============================================================

CARPETA_IMAGENES = Path("imagenes")
CARPETA_SALIDA = Path("resultados_movimiento")

CANTIDAD_MINIMA_IMAGENES = 10

# Activá esto cuando tengas tu modelo entrenado.
USAR_YOLO = True

MODELO_YOLO = "yolov8n.pt"

# Clase 0:
# cabeza o persona_cenital, según cómo hayas entrenado el modelo.
CLASES_YOLO = [0]

CONFIANZA_YOLO = 0.15
IMGSZ_YOLO = 1280

# Flujo óptico mínimo para considerar que hubo movimiento.
FLUJO_MINIMO = 1.5

# Diferencia mínima de intensidad entre imágenes alineadas.
DIFERENCIA_MINIMA = 20

# Área mínima de una zona en movimiento.
AREA_MINIMA = 80

# Evita mostrar cientos de zonas pequeñas.
# Las zonas cercanas se fusionan y solo se dibujan las más grandes.
MAXIMO_ZONAS_DIBUJADAS = 6
DISTANCIA_FUSION_ZONAS = 45

# Una zona debe aparecer en esta cantidad de comparaciones
# para ser considerada movimiento persistente.
MINIMO_COMPARACIONES = 2

# Porcentaje mínimo de movimiento dentro de una detección YOLO.
MOVIMIENTO_MINIMO_EN_DETECCION = 0.12

# Se descartan los bordes porque la alineación puede producir
# zonas artificiales en los extremos de la imagen.
MARGEN_BORDES = 0.06

# Franja usada para encontrar puntos de control del movimiento
# global de la cámara. Los puntos se buscan cerca de los bordes,
# donde normalmente no debería aparecer la persona.
BORDE_PUNTOS_CONTROL = 0.18


# ============================================================
# PREPARAR CARPETAS
# ============================================================

CARPETA_SALIDA.mkdir(exist_ok=True)

imagenes = sorted(
    [
        archivo
        for archivo in CARPETA_IMAGENES.iterdir()
        if archivo.suffix.lower() in [
            ".jpg",
            ".jpeg",
            ".png"
        ]
    ]
)

if len(imagenes) < CANTIDAD_MINIMA_IMAGENES:
    raise RuntimeError(
        f"Se necesitan al menos "
        f"{CANTIDAD_MINIMA_IMAGENES} imágenes, "
        f"pero se encontraron {len(imagenes)}."
    )

print(f"Imágenes encontradas: {len(imagenes)}")


# ============================================================
# LEER PRIMERA IMAGEN
# ============================================================

primera = cv2.imread(str(imagenes[0]))

if primera is None:
    raise RuntimeError(
        f"No se pudo abrir {imagenes[0]}"
    )

alto, ancho = primera.shape[:2]

primera_gris = cv2.cvtColor(
    primera,
    cv2.COLOR_BGR2GRAY
)

primera_gris = cv2.GaussianBlur(
    primera_gris,
    (5, 5),
    0
)

# Esta matriz transforma cada imagen hacia el sistema
# de coordenadas de la primera imagen.
transformacion_acumulada = np.eye(
    3,
    dtype=np.float32
)

imagen_anterior_alineada = primera
gris_anterior_alineada = primera_gris

# Acumula cuántas veces hubo movimiento en cada píxel.
votos_movimiento = np.zeros(
    (alto, ancho),
    dtype=np.uint16
)

# Guarda cuántas veces apareció cada ID de YOLO
# asociado a una zona con movimiento.
apariciones_yolo = {}

modelo = None

if USAR_YOLO:
    print("Cargando modelo YOLO...")
    modelo = YOLO(MODELO_YOLO)
    print("Modelo YOLO cargado.")


# ============================================================
# FUNCIONES
# ============================================================

def calcular_transformacion_actual_a_anterior(
    imagen_actual_gris,
    imagen_anterior_gris
):
    """
    Calcula una homografía usando puntos de control cercanos
    a los bordes. Esos puntos representan el movimiento global
    de la cámara. RANSAC descarta puntos que no siguen ese patrón.
    """

    alto_local, ancho_local = imagen_actual_gris.shape

    # Máscara de búsqueda: solo se permiten puntos dentro de
    # una franja cercana a los cuatro bordes de la imagen.
    mascara_bordes = np.zeros(
        (alto_local, ancho_local),
        dtype=np.uint8
    )

    borde_x = int(
        ancho_local * BORDE_PUNTOS_CONTROL
    )

    borde_y = int(
        alto_local * BORDE_PUNTOS_CONTROL
    )

    mascara_bordes[:borde_y, :] = 255
    mascara_bordes[-borde_y:, :] = 255
    mascara_bordes[:, :borde_x] = 255
    mascara_bordes[:, -borde_x:] = 255

    orb = cv2.ORB_create(
        nfeatures=2500,
        fastThreshold=15
    )

    puntos_actuales, descriptores_actuales = (
        orb.detectAndCompute(
            imagen_actual_gris,
            mascara_bordes
        )
    )

    puntos_anteriores, descriptores_anteriores = (
        orb.detectAndCompute(
            imagen_anterior_gris,
            mascara_bordes
        )
    )

    if (
        descriptores_actuales is None
        or descriptores_anteriores is None
    ):
        return None

    if (
        len(puntos_actuales) < 20
        or len(puntos_anteriores) < 20
    ):
        return None

    comparador = cv2.BFMatcher(
        cv2.NORM_HAMMING
    )

    coincidencias = comparador.knnMatch(
        descriptores_actuales,
        descriptores_anteriores,
        k=2
    )

    buenas = []

    for coincidencia in coincidencias:
        if len(coincidencia) != 2:
            continue

        primera_coincidencia, segunda_coincidencia = (
            coincidencia
        )

        if (
            primera_coincidencia.distance
            < 0.75 * segunda_coincidencia.distance
        ):
            buenas.append(primera_coincidencia)

    if len(buenas) < 15:
        return None

    puntos_origen = np.float32(
        [
            puntos_actuales[
                coincidencia.queryIdx
            ].pt
            for coincidencia in buenas
        ]
    )

    puntos_destino = np.float32(
        [
            puntos_anteriores[
                coincidencia.trainIdx
            ].pt
            for coincidencia in buenas
        ]
    )

    homografia, mascara = cv2.findHomography(
        puntos_origen,
        puntos_destino,
        cv2.RANSAC,
        5.0
    )

    if homografia is None or mascara is None:
        return None

    inliers = int(mascara.sum())

    if inliers < 12:
        return None

    return homografia


def crear_mascara_movimiento(
    gris_anterior,
    gris_actual
):
    """
    Calcula el movimiento que queda después de alinear
    ambas imágenes.
    """

    flujo = cv2.calcOpticalFlowFarneback(
        gris_anterior,
        gris_actual,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=21,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0
    )

    magnitud, _ = cv2.cartToPolar(
        flujo[..., 0],
        flujo[..., 1]
    )

    diferencia = cv2.absdiff(
        gris_anterior,
        gris_actual
    )

    mascara_flujo = (
        magnitud > FLUJO_MINIMO
    )

    mascara_diferencia = (
        diferencia > DIFERENCIA_MINIMA
    )

    mascara = (
        mascara_flujo
        & mascara_diferencia
    ).astype(np.uint8) * 255

    # Eliminar ruido pequeño.
    kernel = np.ones(
        (5, 5),
        np.uint8
    )

    mascara = cv2.morphologyEx(
        mascara,
        cv2.MORPH_OPEN,
        kernel
    )

    mascara = cv2.morphologyEx(
        mascara,
        cv2.MORPH_CLOSE,
        kernel
    )

    mascara = cv2.dilate(
        mascara,
        kernel,
        iterations=1
    )

    # Eliminar los bordes de la imagen.
    margen_x = int(ancho * MARGEN_BORDES)
    margen_y = int(alto * MARGEN_BORDES)

    mascara[:margen_y, :] = 0
    mascara[-margen_y:, :] = 0
    mascara[:, :margen_x] = 0
    mascara[:, -margen_x:] = 0

    return mascara


def obtener_zonas_movimiento(mascara):
    """
    Obtiene rectángulos alrededor de zonas con movimiento.
    """

    contornos, _ = cv2.findContours(
        mascara,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    zonas = []

    for contorno in contornos:

        area = cv2.contourArea(contorno)

        if area < AREA_MINIMA:
            continue

        x, y, w, h = cv2.boundingRect(
            contorno
        )

        zonas.append(
            {
                "x1": x,
                "y1": y,
                "x2": x + w,
                "y2": y + h,
                "area": area
            }
        )

    return fusionar_zonas(zonas)


def zonas_cercanas(zona_a, zona_b):
    """Indica si dos zonas se superponen o están muy cerca."""

    distancia = DISTANCIA_FUSION_ZONAS

    return not (
        zona_a["x2"] + distancia < zona_b["x1"]
        or zona_b["x2"] + distancia < zona_a["x1"]
        or zona_a["y2"] + distancia < zona_b["y1"]
        or zona_b["y2"] + distancia < zona_a["y1"]
    )


def fusionar_zonas(zonas):
    """
    Une zonas cercanas para que la imagen no quede llena
    de recuadros pequeños.
    """

    zonas = sorted(
        zonas,
        key=lambda zona: zona["area"],
        reverse=True
    )

    fusionadas = []

    for zona in zonas:

        fusionada = False

        for existente in fusionadas:

            if not zonas_cercanas(zona, existente):
                continue

            existente["x1"] = min(
                existente["x1"],
                zona["x1"]
            )

            existente["y1"] = min(
                existente["y1"],
                zona["y1"]
            )

            existente["x2"] = max(
                existente["x2"],
                zona["x2"]
            )

            existente["y2"] = max(
                existente["y2"],
                zona["y2"]
            )

            existente["area"] += zona["area"]
            fusionada = True
            break

        if not fusionada:
            fusionadas.append(zona.copy())

    fusionadas = sorted(
        fusionadas,
        key=lambda zona: zona["area"],
        reverse=True
    )

    return fusionadas[:MAXIMO_ZONAS_DIBUJADAS]


def interseccion_suficiente(caja, zona):
    """Comprueba si una detección YOLO pertenece a una zona."""

    x1 = max(caja[0], zona["x1"])
    y1 = max(caja[1], zona["y1"])
    x2 = min(caja[2], zona["x2"])
    y2 = min(caja[3], zona["y2"])

    if x2 <= x1 or y2 <= y1:
        return False

    interseccion = (x2 - x1) * (y2 - y1)

    area_caja = max(1, (caja[2] - caja[0]) * (caja[3] - caja[1]))
    area_zona = max(1, (zona["x2"] - zona["x1"]) * (zona["y2"] - zona["y1"]))

    return interseccion / min(area_caja, area_zona) >= 0.15


def calcular_porcentaje_movimiento(
    mascara,
    x1,
    y1,
    x2,
    y2
):
    """
    Calcula cuánto movimiento hay dentro de un rectángulo.
    """

    x1 = max(0, min(x1, ancho - 1))
    y1 = max(0, min(y1, alto - 1))
    x2 = max(0, min(x2, ancho))
    y2 = max(0, min(y2, alto))

    if x2 <= x1 or y2 <= y1:
        return 0.0

    zona = mascara[y1:y2, x1:x2]

    if zona.size == 0:
        return 0.0

    return float(
        np.count_nonzero(zona)
        / zona.size
    )


def dibujar_etiqueta(imagen, texto, x, y, color):
    """Dibuja texto con fondo para que sea legible."""

    fuente = cv2.FONT_HERSHEY_SIMPLEX
    escala = 0.60
    grosor = 2

    (ancho_texto, alto_texto), base = cv2.getTextSize(
        texto,
        fuente,
        escala,
        grosor
    )

    y = max(alto_texto + base + 4, y)

    cv2.rectangle(
        imagen,
        (x, y - alto_texto - base - 4),
        (x + ancho_texto + 8, y + 4),
        color,
        -1
    )

    cv2.putText(
        imagen,
        texto,
        (x + 4, y),
        fuente,
        escala,
        (0, 0, 0),
        grosor,
        cv2.LINE_AA
    )


def transformar_caja(caja, transformacion):
    """Transforma una caja entre dos sistemas de coordenadas."""

    x1, y1, x2, y2 = caja

    puntos = np.float32(
        [
            [[x1, y1]],
            [[x2, y1]],
            [[x2, y2]],
            [[x1, y2]]
        ]
    )

    puntos_transformados = cv2.perspectiveTransform(
        puntos,
        transformacion
    ).reshape(-1, 2)

    return [
        float(puntos_transformados[:, 0].min()),
        float(puntos_transformados[:, 1].min()),
        float(puntos_transformados[:, 0].max()),
        float(puntos_transformados[:, 1].max())
    ]


# ============================================================
# PROCESAR LAS IMÁGENES
# ============================================================

for numero in range(1, len(imagenes)):

    ruta_actual = imagenes[numero]

    imagen_actual = cv2.imread(
        str(ruta_actual)
    )

    if imagen_actual is None:
        print(
            f"No se pudo abrir {ruta_actual.name}"
        )
        continue

    if imagen_actual.shape[:2] != (
        alto,
        ancho
    ):
        imagen_actual = cv2.resize(
            imagen_actual,
            (ancho, alto)
        )

    gris_actual = cv2.cvtColor(
        imagen_actual,
        cv2.COLOR_BGR2GRAY
    )

    gris_actual = cv2.GaussianBlur(
        gris_actual,
        (5, 5),
        0
    )

    homografia = (
        calcular_transformacion_actual_a_anterior(
            gris_actual,
            gris_anterior_alineada
        )
    )

    if homografia is None:
        print(
            f"{ruta_actual.name}: "
            "no se pudo calcular la alineación"
        )
        continue

    # Actualizar transformación acumulada:
    # actual -> anterior -> primera.
    transformacion_acumulada = (
        transformacion_acumulada
        @ homografia
    )

    imagen_alineada = cv2.warpPerspective(
        imagen_actual,
        transformacion_acumulada,
        (ancho, alto)
    )

    gris_alineada = cv2.cvtColor(
        imagen_alineada,
        cv2.COLOR_BGR2GRAY
    )

    gris_alineada = cv2.GaussianBlur(
        gris_alineada,
        (5, 5),
        0
    )

    mascara_movimiento = (
        crear_mascara_movimiento(
            gris_anterior_alineada,
            gris_alineada
        )
    )

    zonas = obtener_zonas_movimiento(
        mascara_movimiento
    )

    # Acumular movimiento para obtener una imagen final.
    votos_movimiento[
        mascara_movimiento > 0
    ] += 1

    # La alineación se usa internamente para calcular el movimiento.
    # La salida se dibuja sobre la imagen original para evitar que
    # aparezcan bordes negros o que la fotografía quede inclinada.
    transformacion_alineada_a_original = np.linalg.inv(
        transformacion_acumulada
    )

    # Volver a leer la imagen original para garantizar que la salida
    # nunca use la imagen alineada como fondo.
    salida = cv2.imread(str(ruta_actual))

    if salida is None:
        salida = imagen_actual.copy()
    detecciones_yolo = []

    # ========================================================
    # CRUZAR MOVIMIENTO CON YOLO
    # ========================================================

    if USAR_YOLO:

        resultados = modelo.track(
            source=imagen_alineada,
            persist=True,
            tracker="botsort.yaml",
            imgsz=IMGSZ_YOLO,
            conf=CONFIANZA_YOLO,
            classes=CLASES_YOLO,
            verbose=False
        )

        resultado = resultados[0]

        if (
            resultado.boxes is not None
            and len(resultado.boxes) > 0
        ):

            ids = None

            if resultado.boxes.is_track:
                ids = (
                    resultado.boxes.id
                    .int()
                    .cpu()
                    .tolist()
                )

            cajas = (
                resultado.boxes.xyxy
                .cpu()
                .numpy()
            )

            confianzas = (
                resultado.boxes.conf
                .cpu()
                .numpy()
            )

            for indice, (
                caja,
                confianza
            ) in enumerate(
                zip(cajas, confianzas)
            ):

                x1, y1, x2, y2 = [
                    int(valor)
                    for valor in caja
                ]

                porcentaje = (
                    calcular_porcentaje_movimiento(
                        mascara_movimiento,
                        x1,
                        y1,
                        x2,
                        y2
                    )
                )

                if ids is not None:
                    track_id = ids[indice]
                else:
                    track_id = indice

                tiene_movimiento = (
                    porcentaje
                    >= MOVIMIENTO_MINIMO_EN_DETECCION
                )

                if tiene_movimiento:

                    apariciones_yolo[track_id] = (
                        apariciones_yolo.get(
                            track_id,
                            0
                        ) + 1
                    )

                detecciones_yolo.append(
                    {
                        "caja": [x1, y1, x2, y2],
                        "confianza": float(confianza),
                        "porcentaje": porcentaje,
                        "tiene_movimiento": tiene_movimiento
                    }
                )

    # ========================================================
    # DIBUJAR UNA SALIDA LIMPIA
    # ========================================================

    # Las zonas amarillas son movimiento sin una detección
    # compatible de persona. Las verdes tienen coincidencia
    # entre movimiento y YOLO.
    for zona in zonas:

        deteccion_persona = None

        for deteccion in detecciones_yolo:

            if not deteccion["tiene_movimiento"]:
                continue

            if interseccion_suficiente(
                deteccion["caja"],
                zona
            ):
                deteccion_persona = deteccion
                break

        zona_original = transformar_caja(
            [
                zona["x1"],
                zona["y1"],
                zona["x2"],
                zona["y2"]
            ],
            transformacion_alineada_a_original
        )

        x1, y1, x2, y2 = [
            int(valor)
            for valor in zona_original
        ]

        if deteccion_persona is not None:
            color = (0, 255, 0)
            texto = (
                "PERSONA: SI  "
                f"conf={deteccion_persona['confianza']:.2f}"
            )
        else:
            color = (0, 200, 255)
            texto = "PERSONA: NO"

        cv2.rectangle(
            salida,
            (x1, y1),
            (x2, y2),
            color,
            3
        )

        dibujar_etiqueta(
            salida,
            texto,
            x1,
            max(28, y1 - 5),
            color
        )

    # Dibujar solamente las detecciones YOLO que también
    # tienen movimiento residual. Esto evita mostrar cajas
    # que no aportan información a esta imagen.
    for deteccion in detecciones_yolo:

        if not deteccion["tiene_movimiento"]:
            continue

        caja_original = transformar_caja(
            deteccion["caja"],
            transformacion_alineada_a_original
        )

        x1, y1, x2, y2 = [
            int(valor)
            for valor in caja_original
        ]

        cv2.rectangle(
            salida,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            4
        )

    nombre_salida = (
        f"{numero:03d}_"
        f"{ruta_actual.stem}_movimiento.jpg"
    )

    cv2.imwrite(
        str(CARPETA_SALIDA / nombre_salida),
        salida
    )

    nombre_mascara = (
        f"{numero:03d}_mascara.jpg"
    )

    cv2.imwrite(
        str(CARPETA_SALIDA / nombre_mascara),
        mascara_movimiento
    )

    print(
        f"{ruta_actual.name}: "
        f"{len(zonas)} zona(s) con movimiento"
    )

    # La imagen alineada actual pasa a ser la anterior.
    imagen_anterior_alineada = imagen_alineada
    gris_anterior_alineada = gris_alineada


# ============================================================
# CREAR MAPA FINAL DE MOVIMIENTO
# ============================================================

movimiento_persistente = (
    votos_movimiento >= MINIMO_COMPARACIONES
).astype(np.uint8) * 255

zonas_finales = obtener_zonas_movimiento(
    movimiento_persistente
)

mapa_final = primera.copy()

for zona in zonas_finales:

    x1 = zona["x1"]
    y1 = zona["y1"]
    x2 = zona["x2"]
    y2 = zona["y2"]

    cv2.rectangle(
        mapa_final,
        (x1, y1),
        (x2, y2),
        (0, 0, 255),
        4
    )

    cv2.putText(
        mapa_final,
        "MOVIMIENTO PERSISTENTE",
        (x1, max(30, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )

cv2.imwrite(
    str(
        CARPETA_SALIDA
        / "mapa_final_movimiento.jpg"
    ),
    mapa_final
)

cv2.imwrite(
    str(
        CARPETA_SALIDA
        / "mascara_movimiento_persistente.jpg"
    ),
    movimiento_persistente
)


# ============================================================
# RESULTADO FINAL
# ============================================================

print()
print("======================================")
print("ANÁLISIS TERMINADO")
print("======================================")

print(
    f"Zonas con movimiento persistente: "
    f"{len(zonas_finales)}"
)

if USAR_YOLO:

    print()
    print(
        "IDs YOLO con movimiento:"
    )

    for track_id, apariciones in (
        apariciones_yolo.items()
    ):
        print(
            f"  ID {track_id}: "
            f"{apariciones} aparición(es)"
        )

print()
print(
    "Archivos principales:"
)

print(
    "  mapa_final_movimiento.jpg"
)

print(
    "  mascara_movimiento_persistente.jpg"
)

print()
print(
    f"Resultados guardados en: "
    f"{CARPETA_SALIDA}"
)
