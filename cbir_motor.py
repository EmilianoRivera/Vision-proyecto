"""
Motor CBIR (sin interfaz grafica).

Pipeline:
    imagen -> normalizar tamano -> ventanas (media RGB + log-desviacion RGB)
           -> estandarizar (z-score) -> asignar a vocabulario K-Means
           -> histogramas por bandas horizontales -> raiz (Hellinger)
           -> k-NN ponderado por distancia + rechazo a "DESCONOCIDO".

Depende solo de numpy, cv2 y de core_vision (distancia y paso de K-Means).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from core_vision import euclidean_distance_algebraic, paso_kmeans

TAM_NORM = (320, 240)          # (ancho, alto) al que se normaliza TODA imagen
N_BANDAS = 3                   # bandas horizontales: Sup / Med / Inf
NOMBRES_BANDAS = ("Sup", "Med", "Inf")
DESCONOCIDO = "DESCONOCIDO"
EPS_PESO = 1e-3                # suaviza el peso 1/(d+eps) del k-NN
KMAX = 25


# --------------------------------------------------------------------------
# Lectura y caracteristicas por ventana
# --------------------------------------------------------------------------
def leer_imagen_rgb(ruta: str, normalizar: bool = True) -> np.ndarray | None:
    datos = np.fromfile(ruta, dtype=np.uint8)
    img = cv2.imdecode(datos, cv2.IMREAD_COLOR)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if normalizar:
        img = cv2.resize(img, TAM_NORM, interpolation=cv2.INTER_AREA)
    return img


def extraer_ventanas_rgb_con_varianza(
    imagen_rgb: np.ndarray,
    tam_ventana: int,
    n_puntos: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Ventanas w x w en rejilla uniforme, calculadas con imagen integral.
    Retorna X (N, 6) = [media_R, media_G, media_B, std_R, std_G, std_B],
    y los centros xs, ys de cada ventana.
    """
    alto, ancho, _ = imagen_rgb.shape
    w = min(tam_ventana, alto, ancho)
    max_y = max(0, alto - w)
    max_x = max(0, ancho - w)

    aspecto = max(ancho, 1) / max(alto, 1)
    cols = max(1, int(round(np.sqrt(n_puntos * aspecto))))
    filas = max(1, int(np.ceil(n_puntos / cols)))

    y1_lin = np.linspace(0, max_y, filas, dtype=int)
    x1_lin = np.linspace(0, max_x, cols, dtype=int)
    grid_y, grid_x = np.meshgrid(y1_lin, x1_lin, indexing="ij")
    y1 = grid_y.ravel()
    x1 = grid_x.ravel()

    if len(y1) > n_puntos:
        idx = np.linspace(0, len(y1) - 1, n_puntos, dtype=int)
        y1 = y1[idx]
        x1 = x1[idx]

    img_f = imagen_rgb.astype(np.float64)
    integral_sum, integral_sq = cv2.integral2(img_f, sdepth=cv2.CV_64F, sqdepth=cv2.CV_64F)

    y2 = y1 + w
    x2 = x1 + w
    area = float(w * w)

    sumas = integral_sum[y2, x2] - integral_sum[y1, x2] - integral_sum[y2, x1] + integral_sum[y1, x1]
    sumas_sq = integral_sq[y2, x2] - integral_sq[y1, x2] - integral_sq[y2, x1] + integral_sq[y1, x1]

    medias = sumas / area
    varianzas = np.maximum((sumas_sq / area) - (medias ** 2), 0.0)
    X = np.hstack([medias, np.sqrt(varianzas)])

    mitad = w / 2.0
    return X, x1.astype(np.float64) + mitad, y1.astype(np.float64) + mitad


# --------------------------------------------------------------------------
# Vocabulario (K-Means en espacio estandarizado)
# --------------------------------------------------------------------------
def _a_espacio_log(X: np.ndarray) -> np.ndarray:
    """[R,G,B,stdR,stdG,stdB] -> [R,G,B,log1p(std)...] (la std tiene cola larga)."""
    F = np.array(X, dtype=np.float64, copy=True)
    F[:, 3:] = np.log1p(F[:, 3:])
    return F


@dataclass
class Vocabulario:
    centroides: np.ndarray   # (K, 6) en espacio estandarizado
    mu: np.ndarray           # (6,)
    sd: np.ndarray           # (6,)

    @property
    def k(self) -> int:
        return len(self.centroides)

    def transformar(self, X: np.ndarray) -> np.ndarray:
        return (_a_espacio_log(X) - self.mu) / self.sd

    def asignar(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Etiqueta de centroide y distancia al mas cercano (espacio estandarizado)."""
        d = euclidean_distance_algebraic(self.transformar(X), self.centroides)
        etiq = np.argmin(d, axis=1)
        return etiq, d[np.arange(len(d)), etiq]

    def centroides_reales(self) -> np.ndarray:
        """Centroides en unidades originales [R,G,B,stdR,stdG,stdB]."""
        F = self.centroides * self.sd + self.mu
        F[:, 3:] = np.maximum(np.expm1(F[:, 3:]), 0.0)
        return F


def _kmeans_pp(Z: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = len(Z)
    cen = np.empty((k, Z.shape[1]), dtype=np.float64)
    cen[0] = Z[rng.integers(0, n)]
    dist_sq = np.sum((Z - cen[0]) ** 2, axis=1)
    for i in range(1, k):
        total = float(np.sum(dist_sq))
        if total <= 1e-12:
            cen[i] = Z[rng.integers(0, n)]
        else:
            cen[i] = Z[rng.choice(n, p=dist_sq / total)]
            dist_sq = np.minimum(dist_sq, np.sum((Z - cen[i]) ** 2, axis=1))
    return cen


def construir_vocabulario(
    X: np.ndarray,
    k: int,
    semilla: int = 42,
    n_init: int = 3,
    max_iter: int = 60,
) -> tuple[Vocabulario, np.ndarray]:
    """K-Means++ con varios reinicios sobre [media RGB, log-std RGB] estandarizado."""
    F = _a_espacio_log(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Z = (F - mu) / sd
    k = min(k, len(Z))

    mejor = None
    for i in range(n_init):
        rng = np.random.default_rng(semilla + i)
        cen = _kmeans_pp(Z, k, rng)
        for _ in range(max_iter):
            _, cen_nuevo, err = paso_kmeans(Z, cen)
            cen = cen_nuevo
            if err < 1e-4:
                break
        d = euclidean_distance_algebraic(Z, cen)
        inercia = float(np.sum(np.min(d, axis=1) ** 2))
        if mejor is None or inercia < mejor[0]:
            mejor = (inercia, cen, np.argmin(d, axis=1))

    return Vocabulario(mejor[1], mu, sd), mejor[2]


# --------------------------------------------------------------------------
# Vector de escena
# --------------------------------------------------------------------------
def bandas_de(ys: np.ndarray, alto: int, n_bandas: int = N_BANDAS) -> np.ndarray:
    return np.minimum((ys / float(alto) * n_bandas).astype(int), n_bandas - 1)


def vector_escena(
    X: np.ndarray,
    ys: np.ndarray,
    alto: int,
    voc: Vocabulario,
    n_bandas: int = N_BANDAS,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Retorna:
        vec: (n_bandas*K,) raiz del histograma por banda (distancia Euclidiana = Hellinger),
             con norma 1.
        etiq: centroide asignado a cada ventana.
        err_cuant: distancia media ventana->centroide (que tan "ajena" es la imagen
                   al vocabulario).
    """
    etiq, dmin = voc.asignar(X)
    banda = bandas_de(ys, alto, n_bandas)
    k = voc.k
    vec = np.zeros((n_bandas, k), dtype=np.float64)
    for b in range(n_bandas):
        m = banda == b
        if np.any(m):
            h = np.bincount(etiq[m], minlength=k).astype(np.float64)
            vec[b] = np.sqrt(h / h.sum())
    return vec.ravel() / np.sqrt(n_bandas), etiq, float(np.mean(dmin))


def histogramas_de_vector(vec: np.ndarray, n_bandas: int = N_BANDAS) -> np.ndarray:
    """Recupera los histogramas (n_bandas, K) en proporcion [0,1] desde el vector."""
    return ((vec * np.sqrt(n_bandas)) ** 2).reshape(n_bandas, -1)


# --------------------------------------------------------------------------
# k-NN ponderado + rechazo
# --------------------------------------------------------------------------
def votar(etiquetas_vecinos: np.ndarray, dists: np.ndarray) -> tuple[str, float]:
    """Voto ponderado por 1/(d+eps). Retorna (clase, fraccion del peso total)."""
    pesos = 1.0 / (np.asarray(dists, dtype=np.float64) + EPS_PESO)
    acum: dict[str, float] = {}
    for e, p in zip(etiquetas_vecinos, pesos):
        acum[str(e)] = acum.get(str(e), 0.0) + float(p)
    clase = max(acum, key=acum.get)
    return clase, acum[clase] / sum(acum.values())


@dataclass
class Resultado:
    clase_votada: str
    final: str                 # clase_votada o DESCONOCIDO
    confianza: float
    desconocido: bool
    motivos: list[str]
    idx_vecinos: np.ndarray    # ordenados por distancia (al menos 3)
    dists_vecinos: np.ndarray
    score_knn: float
    umbral_knn: float
    err_cuant: float
    umbral_cuant: float


class ModeloCBIR:
    """Dataset indexado + calibracion de rechazo. Guarda los parametros con los que se construyo."""

    def __init__(
        self,
        voc: Vocabulario,
        matriz: np.ndarray,
        etiquetas: list[str],
        rutas: list[str],
        errs_cuant: np.ndarray,
        tam_ventana: int,
        n_puntos: int,
        n_bandas: int = N_BANDAS,
    ):
        if len(matriz) < 2:
            raise ValueError("Se necesitan al menos 2 imagenes en el dataset.")
        self.voc = voc
        self.matriz = matriz
        self.etiquetas = np.array(etiquetas)
        self.rutas = list(rutas)
        self.errs_cuant = np.asarray(errs_cuant, dtype=np.float64)
        self.w = tam_ventana
        self.n_puntos = n_puntos
        self.n_bandas = n_bandas

        # Vecinos "leave-one-out": cada imagen contra el resto del dataset
        self.kmax = min(KMAX, len(matriz) - 1)
        D = euclidean_distance_algebraic(matriz, matriz)
        np.fill_diagonal(D, np.inf)
        orden = np.argsort(D, axis=1)[:, : self.kmax]
        self._orden_loo = orden
        self._dist_loo = np.take_along_axis(D, orden, axis=1)

    # -- umbrales de rechazo ------------------------------------------------
    def umbrales(self, k: int, percentil: float, tolerancia: float) -> tuple[float, float]:
        k = int(np.clip(k, 1, self.kmax))
        s = self._dist_loo[:, :k].mean(axis=1)
        thr_knn = float(np.percentile(s, percentil)) * tolerancia
        thr_q = float(np.percentile(self.errs_cuant, percentil)) * tolerancia
        return thr_knn, thr_q

    # -- clasificacion ------------------------------------------------------
    def clasificar(
        self,
        vec: np.ndarray,
        err_cuant: float,
        k: int,
        percentil: float,
        tolerancia: float,
    ) -> Resultado:
        k = int(np.clip(k, 1, self.kmax))
        d = euclidean_distance_algebraic(vec.reshape(1, -1), self.matriz).ravel()
        idx = np.argsort(d)[: max(k, 3)]
        idx_k = idx[:k]

        clase, conf = votar(self.etiquetas[idx_k], d[idx_k])
        score = float(np.mean(d[idx_k]))
        thr_knn, thr_q = self.umbrales(k, percentil, tolerancia)

        motivos = []
        if score > thr_knn:
            motivos.append(f"distancia a vecinos {score:.3f} > umbral {thr_knn:.3f}")
        if err_cuant > thr_q:
            motivos.append(f"error de cuantizacion {err_cuant:.3f} > umbral {thr_q:.3f}")

        desconocido = bool(motivos)
        return Resultado(
            clase_votada=clase,
            final=DESCONOCIDO if desconocido else clase,
            confianza=conf,
            desconocido=desconocido,
            motivos=motivos,
            idx_vecinos=idx,
            dists_vecinos=d[idx],
            score_knn=score,
            umbral_knn=thr_knn,
            err_cuant=err_cuant,
            umbral_cuant=thr_q,
        )

    # -- evaluacion honesta (leave-one-out) --------------------------------
    def evaluar_loo(self, k: int, percentil: float, tolerancia: float) -> dict:
        k = int(np.clip(k, 1, self.kmax))
        n = len(self.matriz)
        pred = np.empty(n, dtype=object)
        for i in range(n):
            idx = self._orden_loo[i, :k]
            pred[i], _ = votar(self.etiquetas[idx], self._dist_loo[i, :k])

        aciertos = pred == self.etiquetas
        por_clase = {}
        for c in sorted(set(self.etiquetas)):
            m = self.etiquetas == c
            por_clase[c] = (int(np.sum(aciertos[m])), int(np.sum(m)))

        conteo: dict[tuple[str, str], int] = {}
        for real, p in zip(self.etiquetas, pred):
            if real != p:
                conteo[(str(real), str(p))] = conteo.get((str(real), str(p)), 0) + 1
        confusiones = sorted(conteo.items(), key=lambda kv: kv[1], reverse=True)

        thr_knn, thr_q = self.umbrales(k, percentil, tolerancia)
        s = self._dist_loo[:, :k].mean(axis=1)
        tasa_rechazo = float(np.mean((s > thr_knn) | (self.errs_cuant > thr_q)))

        return {
            "exactitud": float(np.mean(aciertos)),
            "por_clase": por_clase,
            "confusiones": confusiones,
            "tasa_rechazo_dataset": tasa_rechazo,
            "umbral_knn": thr_knn,
            "umbral_cuant": thr_q,
        }