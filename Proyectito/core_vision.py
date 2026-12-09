import os
import subprocess
import numpy as np
import cv2

WINDOW_SIZES = (1, 3, 5, 7, 9)
MAX_RGB_DIST = float(np.sqrt(3.0 * (255.0 ** 2)))  # ~441.6729

COLORES = [
    "#e6194b",  # rojo
    "#3cb44b",  # verde
    "#ffe119",  # amarillo
    "#4363d8",  # azul
    "#f58231",  # naranja
    "#911eb4",  # morado
    "#42d4f4",  # cian
    "#f032e6",  # magenta
    "#bfef45",  # lima
    "#ffffff",  # blanco
]


def euclidean_distance_algebraic(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Calcula distancia Euclidiana entre filas de X (N, D) y Y (M, D) -> (N, M)."""
    X_sq = np.sum(X ** 2, axis=1, keepdims=True)
    Y_sq = np.sum(Y ** 2, axis=1)
    dot_product = 2.0 * np.dot(X, Y.T)
    sq_dist = np.maximum(X_sq + Y_sq - dot_product, 0.0)
    return np.sqrt(sq_dist)


def paso_kmeans(
    X: np.ndarray,
    centroides: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Ejecuta una iteración de K-Means desde cero."""
    distancias = euclidean_distance_algebraic(X, centroides)
    etiquetas = np.argmin(distancias, axis=1)

    k = len(centroides)
    nuevos = np.empty_like(centroides, dtype=np.float64)
    for c in range(k):
        mask = etiquetas == c
        if np.any(mask):
            nuevos[c] = np.mean(X[mask], axis=0)
        else:
            mas_lejano = int(np.argmax(np.min(distancias, axis=1)))
            nuevos[c] = X[mas_lejano]

    error = float(np.linalg.norm(nuevos - centroides))
    return etiquetas, nuevos, error


def calcular_semejanza(X: np.ndarray, centroides: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Calcula distancia Euclidiana (N, K) y semejanza normalizada en [0.0, 1.0] (N, K)
    entre N vectores RGB y K centroides en espacio de color RGB.
    """
    distancias = euclidean_distance_algebraic(X, centroides)
    semejanza = np.clip(1.0 - (distancias / MAX_RGB_DIST), 0.0, 1.0)
    return distancias, semejanza


def extraer_ventanas_rgb(
    imagen_rgb: np.ndarray,
    tam_ventana: int,
    max_muestras: int | None = None,
    semilla: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extrae ventanas cuadradas de tamaño `tam_ventana x tam_ventana` sobre `imagen_rgb` (H, W, 3).
    Representa cada ventana mediante su vector promedio RGB [R, G, B].

    Retorna:
        X: array (N, 3) con el promedio RGB de cada ventana.
        xs: array (N,) con coordenada X del centro de la ventana.
        ys: array (N,) con coordenada Y del centro de la ventana.
    """
    if tam_ventana not in WINDOW_SIZES:
        raise ValueError(f"Tamaño de ventana no soportado: {tam_ventana}. Usa {WINDOW_SIZES}.")

    alto, ancho, _ = imagen_rgb.shape
    if tam_ventana > alto or tam_ventana > ancho:
        raise ValueError(f"La ventana {tam_ventana}x{tam_ventana} excede {ancho}x{alto}.")

    integral = cv2.integral(imagen_rgb.astype(np.float64), sdepth=cv2.CV_64F)
    max_y = alto - tam_ventana
    max_x = ancho - tam_ventana
    area = float(tam_ventana * tam_ventana)

    yy = np.arange(0, max_y + 1)
    xx = np.arange(0, max_x + 1)
    grid_y, grid_x = np.meshgrid(yy, xx, indexing="ij")
    top_ys = grid_y.ravel()
    top_xs = grid_x.ravel()

    if max_muestras is not None and len(top_ys) > max_muestras:
        rng = np.random.default_rng(semilla)
        idx = rng.choice(len(top_ys), size=max_muestras, replace=False)
        top_ys = top_ys[idx]
        top_xs = top_xs[idx]

    y1 = top_ys
    x1 = top_xs
    y2 = y1 + tam_ventana
    x2 = x1 + tam_ventana

    sumas = (
        integral[y2, x2]
        - integral[y1, x2]
        - integral[y2, x1]
        + integral[y1, x1]
    )
    X = sumas / area
    mitad = tam_ventana / 2.0
    xs = x1.astype(np.float64) + mitad
    ys = y1.astype(np.float64) + mitad
    return X, xs, ys


def semejanza_pixel_a_ventana(
    imagen_rgb: np.ndarray,
    y_px: int,
    x_px: int,
    y_win: int,
    x_win: int,
    tam_ventana: int,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Mide qué tanto se parece un píxel (y_px, x_px) al promedio RGB de una ventana
    `tam_ventana x tam_ventana` cuya esquina superior izquierda está en (y_win, x_win).
    """
    alto, ancho, _ = imagen_rgb.shape
    y_px = int(np.clip(y_px, 0, alto - 1))
    x_px = int(np.clip(x_px, 0, ancho - 1))

    y1 = int(np.clip(y_win, 0, max(0, alto - tam_ventana)))
    x1 = int(np.clip(x_win, 0, max(0, ancho - tam_ventana)))
    y2 = min(alto, y1 + tam_ventana)
    x2 = min(ancho, x1 + tam_ventana)

    rgb_pixel = imagen_rgb[y_px, x_px].astype(np.float64)
    ventana_patch = imagen_rgb[y1:y2, x1:x2].astype(np.float64)
    rgb_ventana = np.mean(ventana_patch.reshape(-1, 3), axis=0)

    dist = float(np.linalg.norm(rgb_pixel - rgb_ventana))
    sem = max(0.0, 1.0 - (dist / MAX_RGB_DIST))
    return sem * 100.0, rgb_pixel, rgb_ventana


def guardar_dataset_txt(
    ruta_txt: str,
    nombre_imagen: str,
    contexto: str,
    tam_ventana: int,
    X: np.ndarray,
    etiquetas_cluster: np.ndarray,
    nombres_clases: dict[int, str],
) -> None:
    """Guarda vectores RGB, etiqueta de clase, cluster y tamaño de ventana en .txt."""
    os.makedirs(os.path.dirname(ruta_txt), exist_ok=True)
    with open(ruta_txt, "w", encoding="utf-8") as f:
        f.write(f"# imagen: {nombre_imagen}\n")
        f.write(f"# contexto: {contexto}\n")
        f.write(f"# ventana: {tam_ventana}x{tam_ventana}\n")
        f.write("# columnas: cluster_id|etiqueta_clase|r|g|b\n")
        for vec, cid in zip(X, etiquetas_cluster):
            cid_int = int(cid)
            etiqueta = nombres_clases.get(cid_int, f"Clase_{cid_int}").replace("|", "/")
            f.write(f"{cid_int}|{etiqueta}|{vec[0]:.4f}|{vec[1]:.4f}|{vec[2]:.4f}\n")


def cargar_dataset_txt(ruta_txt: str) -> dict:
    """Lee un archivo .txt generado en la Fase 1."""
    info = {
        "ruta_txt": ruta_txt,
        "imagen": os.path.basename(ruta_txt),
        "contexto": os.path.basename(os.path.dirname(ruta_txt)),
        "ventana": None,
        "X": np.empty((0, 3), dtype=np.float64),
        "clases": [],
    }
    xs_list: list[list[float]] = []
    clases_list: list[str] = []

    with open(ruta_txt, "r", encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if not linea:
                continue
            if linea.startswith("# imagen:"):
                info["imagen"] = linea.split(":", 1)[1].strip()
            elif linea.startswith("# contexto:"):
                info["contexto"] = linea.split(":", 1)[1].strip()
            elif linea.startswith("# ventana:"):
                info["ventana"] = linea.split(":", 1)[1].strip()
            elif linea.startswith("#"):
                continue
            else:
                partes = linea.split("|")
                if len(partes) >= 5:
                    clases_list.append(partes[1].strip())
                    xs_list.append([float(partes[2]), float(partes[3]), float(partes[4])])

    if xs_list:
        info["X"] = np.array(xs_list, dtype=np.float64)
        info["clases"] = clases_list
    return info


def knn_clasificar_desde_cero(
    X_train: np.ndarray,
    y_train: list[str],
    X_test: np.ndarray,
    k: int = 5,
    tam_bloque: int = 400,
) -> list[str]:
    """Clasificador K-NN desde cero por votación mayoritaria usando distancia Euclidiana."""
    if len(X_train) == 0 or len(X_test) == 0:
        return []

    k_real = min(max(1, k), len(X_train))
    y_arr = np.array(y_train)
    predicciones: list[str] = []

    for inicio in range(0, len(X_test), tam_bloque):
        lote = X_test[inicio : inicio + tam_bloque]
        dists = euclidean_distance_algebraic(lote, X_train)
        vecinos_idx = np.argpartition(dists, kth=k_real - 1, axis=1)[:, :k_real]
        for fila in vecinos_idx:
            valores, cuentas = np.unique(y_arr[fila], return_counts=True)
            predicciones.append(str(valores[int(np.argmax(cuentas))]))

    return predicciones


def hablar_clase_ganadora(texto: str) -> None:
    """Reproduce por bocina el nombre de la clase ganadora (TTS)."""
    print(f"[TTS] Reproduciendo clase ganadora: {texto}")
    try:
        import pyttsx3

        motor = pyttsx3.init()
        motor.say(texto)
        motor.runAndWait()
        return
    except Exception:
        pass

    for comando in (
        ["spd-say", texto],
        ["espeak", "-v", "es", texto],
        ["espeak-ng", "-v", "es", texto],
        ["say", texto],
    ):
        try:
            subprocess.run(
                comando,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        except (FileNotFoundError, subprocess.SubprocessError):
            continue

    print("[TTS] No se encontró un motor TTS instalado en el sistema.")