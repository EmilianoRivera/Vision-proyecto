import os
import shutil
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

import numpy as np
import cv2
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from core_vision import (
    COLORES,
    MAX_RGB_DIST,
    WINDOW_SIZES,
    euclidean_distance_algebraic,
    guardar_dataset_txt,
    paso_kmeans,
    semejanza_pixel_a_ventana,
)


class Fase1DatasetApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Fase 1 - K-Means previo y Expansión por Semejanza")
        root.geometry("1540x950")

        self.imagen = None
        self.ruta_actual = None
        self.alto = self.ancho = 0

        # Puntos y ventanas iniciales (para K-Means)
        self.puntos_xy: list[tuple[int, int]] = []
        self.X_ventanas: np.ndarray | None = None          # (N, 3) promedio RGB de cada ventana
        self.xs_ventanas: np.ndarray | None = None         # (N,) X de puntos iniciales
        self.ys_ventanas: np.ndarray | None = None         # (N,) Y de puntos iniciales
        self.etiquetas_puntos: np.ndarray | None = None    # (N,) cluster/clase 0..K-1 de K-Means
        self.centroides: np.ndarray | None = None          # (K, 3) centroides de las K clases

        # Expansión sobre la imagen completa en K clases (0..K-1, -1 sin asignar)
        self.mascara_clases: np.ndarray | None = None      # (H, W) int32
        self.X: np.ndarray | None = None                   # (M, 3) RGB de muestras/píxeles finales
        self.xs: np.ndarray | None = None                  # (M,) X finales
        self.ys: np.ndarray | None = None                  # (M,) Y finales
        self.etiquetas_clases: np.ndarray | None = None    # (M,) clase 0..K-1 de cada muestra final
        self.etiquetas_texto: dict[int, str] = {}

        self.k_clases = 3
        self.fase_kmeans_lista = False
        self.iteracion = 0
        self.corriendo = False
        self.terminado = False

        self.var_puntos = tk.IntVar(value=80)
        self.var_ventana = tk.IntVar(value=5)
        self.var_clases = tk.IntVar(value=3)
        self.var_umbral = tk.DoubleVar(value=0.72)
        self.var_iter_km = tk.IntVar(value=30)
        self.var_iter = tk.IntVar(value=120)
        self.var_tol = tk.StringVar(value="1e-4")
        self.var_delay = tk.IntVar(value=200)
        self.var_contexto = tk.StringVar(value="Playa")
        self.var_ruta = tk.StringVar(value="(sin imagen)")

        self._construir_ui()

        ruta_def = os.path.join(os.path.dirname(os.path.abspath(__file__)), "BanderaEU.jpeg")
        if os.path.exists(ruta_def):
            self.cargar_imagen(ruta_def)

    def _construir_ui(self):
        panel = ttk.Frame(self.root, padding=10)
        panel.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Button(panel, text="Cargar imagen de entrenamiento", command=self.elegir_imagen).pack(fill=tk.X)
        ttk.Label(panel, textvariable=self.var_ruta, wraplength=230, foreground="#555").pack(
            anchor="w", pady=(2, 8)
        )

        form = ttk.LabelFrame(panel, text="Parámetros de ventana y clases", padding=8)
        form.pack(fill=tk.X)

        combo_vent = ttk.Combobox(
            form,
            values=[str(w) for w in WINDOW_SIZES],
            state="readonly",
            width=8,
        )
        combo_vent.set(str(self.var_ventana.get()))
        combo_vent.bind("<<ComboboxSelected>>", lambda e: self.var_ventana.set(int(combo_vent.get())))

        filas = [
            ("Número de puntos", ttk.Spinbox(form, from_=1, to=5000, width=10, textvariable=self.var_puntos)),
            ("Tamaño ventana (w x w)", combo_vent),
            ("Número de clases (K)", ttk.Spinbox(form, from_=1, to=10, width=10, textvariable=self.var_clases)),
            ("Semejanza mín. (0.0-1.0)", ttk.Spinbox(form, from_=0.0, to=0.99, increment=0.02, width=10, textvariable=self.var_umbral)),
            ("Iteraciones K-Means", ttk.Spinbox(form, from_=1, to=500, width=10, textvariable=self.var_iter_km)),
            ("Máx. pasos expansión", ttk.Spinbox(form, from_=1, to=2000, width=10, textvariable=self.var_iter)),
            ("Tolerancia", ttk.Entry(form, width=12, textvariable=self.var_tol)),
            ("Pausa animación (ms)", ttk.Spinbox(form, from_=0, to=5000, increment=50, width=10, textvariable=self.var_delay)),
        ]
        for i, (txt, widget) in enumerate(filas):
            ttk.Label(form, text=txt).grid(row=i, column=0, sticky="w", pady=2)
            widget.grid(row=i, column=1, sticky="e", padx=(8, 0), pady=2)

        acciones = ttk.LabelFrame(panel, text="1) K-Means previo -> 2) Expansión", padding=8)
        acciones.pack(fill=tk.X, pady=8)

        ttk.Button(acciones, text="1. Colocar ventanas y ejecutar K-Means", command=self.ejecutar_kmeans_previo).pack(
            fill=tk.X, pady=2
        )
        ttk.Button(acciones, text="2. Expandir clases (Siguiente paso)", command=self.paso_manual).pack(
            fill=tk.X, pady=2
        )
        ttk.Button(acciones, text="Expandir automático", command=self.ejecutar_auto).pack(fill=tk.X, pady=2)
        ttk.Button(acciones, text="Detener", command=self.detener).pack(fill=tk.X, pady=2)
        ttk.Button(acciones, text="Reiniciar expansión", command=self.reiniciar).pack(fill=tk.X, pady=2)
        ttk.Button(acciones, text="Medir semejanza píxel vs. ventana", command=self.probar_pixel_ventana).pack(
            fill=tk.X, pady=2
        )

        guardar_box = ttk.LabelFrame(panel, text="Etiquetado y guardado (.txt)", padding=8)
        guardar_box.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(guardar_box, text="Carpeta / Contexto (ej. Playa):").pack(anchor="w")
        ttk.Entry(guardar_box, textvariable=self.var_contexto).pack(fill=tk.X, pady=(2, 6))

        ttk.Button(guardar_box, text="3. Asignar etiquetas a clases", command=self.etiquetar_clusters).pack(
            fill=tk.X, pady=2
        )
        ttk.Button(guardar_box, text="4. Guardar imagen y .txt", command=self.guardar_todo).pack(
            fill=tk.X, pady=2
        )

        ttk.Label(panel, text="Registro de K-Means y expansión").pack(anchor="w")
        caja = ttk.Frame(panel)
        caja.pack(fill=tk.BOTH, expand=True)
        self.log = tk.Text(caja, width=36, height=10, state="disabled", font=("Consolas", 9))
        sb = ttk.Scrollbar(caja, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        self.log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        derecha = ttk.Frame(self.root)
        derecha.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.fig = Figure(figsize=(12, 8.5))
        gs = self.fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0])
        self.ax = self.fig.add_subplot(gs[0, 0])
        self.ax3d = self.fig.add_subplot(gs[0, 1], projection="3d")
        self.ax_orig = self.fig.add_subplot(gs[1, :])
        self.ax.axis("off")
        self.ax_orig.axis("off")

        self.canvas = FigureCanvasTkAgg(self.fig, master=derecha)
        NavigationToolbar2Tk(self.canvas, derecha).update()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.estado = tk.StringVar(value="Carga una imagen para comenzar la Fase 1.")
        ttk.Label(self.root, textvariable=self.estado, relief="sunken", anchor="w").pack(
            side=tk.BOTTOM, fill=tk.X
        )

    def escribir(self, texto: str):
        self.log.configure(state="normal")
        self.log.insert(tk.END, texto + "\n")
        self.log.see(tk.END)
        self.log.configure(state="disabled")

    def limpiar_log(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", tk.END)
        self.log.configure(state="disabled")

    def elegir_imagen(self):
        ruta = filedialog.askopenfilename(
            title="Selecciona una imagen",
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("Todos", "*.*")],
        )
        if ruta:
            self.cargar_imagen(ruta)

    def cargar_imagen(self, ruta: str):
        datos = np.fromfile(ruta, dtype=np.uint8)
        img = cv2.imdecode(datos, cv2.IMREAD_COLOR)
        if img is None:
            messagebox.showerror("Error", f"No se pudo leer la imagen:\n{ruta}")
            return
        self.ruta_actual = ruta
        self.imagen = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.alto, self.ancho, _ = self.imagen.shape
        self.var_ruta.set(os.path.basename(ruta))
        self.detener()
        self._reset_estado_datos()
        self.limpiar_log()
        self.escribir(f"Imagen: {self.ancho} x {self.alto} px")
        self.dibujar("Imagen cargada")
        self.estado.set("Imagen cargada. Ejecuta '1. Colocar ventanas y ejecutar K-Means'.")

    def _reset_estado_datos(self):
        self.puntos_xy = []
        self.X_ventanas = self.xs_ventanas = self.ys_ventanas = None
        self.etiquetas_puntos = self.centroides = None
        self.mascara_clases = None
        self.X = self.xs = self.ys = self.etiquetas_clases = None
        self.etiquetas_texto.clear()
        self.fase_kmeans_lista = False
        self.iteracion = 0
        self.terminado = False

    def leer_parametros(self):
        try:
            n_puntos = int(self.var_puntos.get())
            w = int(self.var_ventana.get())
            k = int(self.var_clases.get())
            umbral = float(self.var_umbral.get())
            iter_km = int(self.var_iter_km.get())
            max_exp = int(self.var_iter.get())
            tol = float(self.var_tol.get())
        except (ValueError, tk.TclError):
            messagebox.showerror("Error", "Revisa que los parámetros sean números válidos.")
            return None
        if (
            w not in WINDOW_SIZES
            or n_puntos < 1
            or k < 1
            or iter_km < 1
            or max_exp < 1
            or tol < 0
            or not (0.0 <= umbral <= 1.0)
        ):
            messagebox.showerror("Error", "Parámetros fuera de rango (semejanza entre 0.0 y 1.0).")
            return None
        if k > n_puntos:
            messagebox.showerror("Error", "El número de clases (K) no puede ser mayor que el número de puntos.")
            return None
        return n_puntos, w, k, umbral, iter_km, max_exp, tol

    def _nombre_clase(self, cid: int) -> str:
        return self.etiquetas_texto.get(cid, f"Clase {cid + 1}")

    def _extraer_ventanas_alrededor_puntos(self, n_puntos: int, w: int):
        """Coloca una ventana w x w alrededor de cada punto y calcula su promedio RGB."""
        assert self.imagen is not None
        img_f = self.imagen.astype(np.float64)
        mitad = w // 2

        ys = np.random.randint(0, self.alto, size=n_puntos)
        xs = np.random.randint(0, self.ancho, size=n_puntos)

        self.puntos_xy = []
        vectores: list[np.ndarray] = []
        xs_list: list[float] = []
        ys_list: list[float] = []

        for px, py in zip(xs, ys):
            px_i, py_i = int(px), int(py)
            y1 = max(0, py_i - mitad)
            y2 = min(self.alto, py_i + mitad + 1)
            x1 = max(0, px_i - mitad)
            x2 = min(self.ancho, px_i + mitad + 1)

            parche = img_f[y1:y2, x1:x2]
            prom_rgb = np.mean(parche.reshape(-1, 3), axis=0)

            self.puntos_xy.append((px_i, py_i))
            vectores.append(prom_rgb)
            xs_list.append(float(px_i))
            ys_list.append(float(py_i))

        self.X_ventanas = np.array(vectores, dtype=np.float64)
        self.xs_ventanas = np.array(xs_list, dtype=np.float64)
        self.ys_ventanas = np.array(ys_list, dtype=np.float64)

    def _preparar_mascara_desde_kmeans(self, w: int):
        """
        Pinta las ventanas iniciales en la máscara de la imagen con la clase
        0..K-1 asignada por K-Means, reduciendo el costo posterior de expansión.
        """
        assert (
            self.X_ventanas is not None
            and self.xs_ventanas is not None
            and self.ys_ventanas is not None
            and self.etiquetas_puntos is not None
        )
        self.mascara_clases = np.full((self.alto, self.ancho), -1, dtype=np.int32)
        mitad = w // 2

        for px, py, cid in zip(self.xs_ventanas, self.ys_ventanas, self.etiquetas_puntos):
            x1 = max(0, int(px) - mitad)
            x2 = min(self.ancho, int(px) + mitad + 1)
            y1 = max(0, int(py) - mitad)
            y2 = min(self.alto, int(py) + mitad + 1)
            self.mascara_clases[y1:y2, x1:x2] = int(cid)

        self._sincronizar_muestras_desde_mascara()

    def _sincronizar_muestras_desde_mascara(self):
        """Actualiza X, xs, ys, etiquetas_clases y centroides a partir de los píxeles asignados."""
        assert self.mascara_clases is not None and self.imagen is not None
        img_f = self.imagen.astype(np.float64)
        ys_idx, xs_idx = np.where(self.mascara_clases >= 0)

        if len(xs_idx) == 0:
            self.X = np.empty((0, 3), dtype=np.float64)
            self.xs = np.empty((0,), dtype=np.float64)
            self.ys = np.empty((0,), dtype=np.float64)
            self.etiquetas_clases = np.empty((0,), dtype=np.int32)
            return

        clases_all = self.mascara_clases[ys_idx, xs_idx]
        rgb_all = img_f[ys_idx, xs_idx]

        # Recalcular centroides reales de cada clase con los píxeles adoptados
        if self.centroides is None:
            self.centroides = np.zeros((self.k_clases, 3), dtype=np.float64)
        for c in range(self.k_clases):
            m_c = clases_all == c
            if np.any(m_c):
                self.centroides[c] = np.mean(rgb_all[m_c], axis=0)

        # Submuestreo solo para visualización/guardado ligero si hay muchos píxeles
        max_guardado = 4000
        if len(xs_idx) > max_guardado:
            rng = np.random.default_rng(42)
            sel = rng.choice(len(xs_idx), size=max_guardado, replace=False)
            xs_idx = xs_idx[sel]
            ys_idx = ys_idx[sel]
            clases_all = clases_all[sel]
            rgb_all = rgb_all[sel]

        self.X = rgb_all
        self.xs = xs_idx.astype(np.float64)
        self.ys = ys_idx.astype(np.float64)
        self.etiquetas_clases = clases_all.astype(np.int32)

    def ejecutar_kmeans_previo(self):
        """Paso 1: Extrae ventanas alrededor de los puntos y ejecuta K-Means primero."""
        if self.imagen is None:
            messagebox.showwarning("Aviso", "Primero carga una imagen.")
            return
        params = self.leer_parametros()
        if params is None:
            return
        n_puntos, w, k, _, iter_km, _, tol = params
        self.detener()

        self.k_clases = k
        self.iteracion = 0
        self.terminado = False
        self.etiquetas_texto = {i: f"Clase {i + 1}" for i in range(k)}

        self._extraer_ventanas_alrededor_puntos(n_puntos, w)
        assert self.X_ventanas is not None

        centroides = self.X_ventanas[:k].copy()
        etiquetas = np.zeros(len(self.X_ventanas), dtype=np.int32)

        for _ in range(iter_km):
            etiquetas, nuevos_c, err = paso_kmeans(self.X_ventanas, centroides)
            centroides = nuevos_c
            if err <= tol:
                break

        self.etiquetas_puntos = etiquetas
        self.centroides = centroides
        self.fase_kmeans_lista = True
        self._preparar_mascara_desde_kmeans(w)

        self.limpiar_log()
        self.escribir(f"K-Means completado sobre {n_puntos} ventanas ({w}x{w}) en K={k} clases.")
        for c in range(k):
            cnt = int(np.sum(self.etiquetas_puntos == c))
            rgb = self.centroides[c]
            self.escribir(f"  Clase {c + 1}: {cnt} puntos iniciales | RGB=({rgb[0]:.1f}, {rgb[1]:.1f}, {rgb[2]:.1f})")

        self.dibujar(f"K-Means listo ({k} clases) -> Listo para expandir")
        self.estado.set("K-Means listo. Ahora expande las clases por semejanza en los bordes.")

    def _paso_expansion_clases(self, umbral_semejanza: float) -> tuple[int, float]:
        """
        Paso 2: Revisa solo los píxeles vecinos en los límites de las K clases ya formadas.
        Si un píxel vecino tiene semejanza >= umbral con el centroide de la clase vecina,
        la clase lo adopta y crece.
        """
        assert self.mascara_clases is not None and self.imagen is not None and self.centroides is not None
        img_f = self.imagen.astype(np.float64)
        mascara = self.mascara_clases.copy()
        centroides_prev = self.centroides.copy()

        # Solo píxeles libres (-1) que tocan alguna región ya asignada (>= 0)
        libre = mascara == -1
        borde = np.zeros_like(libre)
        borde[1:, :] |= libre[1:, :] & (mascara[:-1, :] >= 0)
        borde[:-1, :] |= libre[:-1, :] & (mascara[1:, :] >= 0)
        borde[:, 1:] |= libre[:, 1:] & (mascara[:, :-1] >= 0)
        borde[:, :-1] |= libre[:, :-1] & (mascara[:, 1:] >= 0)

        by, bx = np.where(borde)
        if len(bx) == 0:
            return 0, 0.0

        # Evaluar semejanza de los píxeles de borde contra los K centroides en lote
        rgb_borde = img_f[by, bx]  # (B, 3)
        dists = euclidean_distance_algebraic(rgb_borde, centroides_prev)  # (B, K)
        sems = np.clip(1.0 - (dists / MAX_RGB_DIST), 0.0, 1.0)  # (B, K)

        adoptados = 0
        for idx_p, (y, x) in enumerate(zip(by, bx)):
            clases_vecinas: set[int] = set()
            if y > 0 and mascara[y - 1, x] >= 0:
                clases_vecinas.add(int(mascara[y - 1, x]))
            if y + 1 < self.alto and mascara[y + 1, x] >= 0:
                clases_vecinas.add(int(mascara[y + 1, x]))
            if x > 0 and mascara[y, x - 1] >= 0:
                clases_vecinas.add(int(mascara[y, x - 1]))
            if x + 1 < self.ancho and mascara[y, x + 1] >= 0:
                clases_vecinas.add(int(mascara[y, x + 1]))

            mejor_c = -1
            mejor_s = -1.0
            for c in clases_vecinas:
                s = float(sems[idx_p, c])
                if s > mejor_s:
                    mejor_s = s
                    mejor_c = c

            if mejor_c >= 0 and mejor_s >= umbral_semejanza:
                mascara[y, x] = mejor_c
                adoptados += 1

        self.mascara_clases = mascara
        self._sincronizar_muestras_desde_mascara()
        error = float(np.linalg.norm(self.centroides - centroides_prev))
        return adoptados, error

    def _construir_vista_segmentada(self) -> np.ndarray | None:
        if self.imagen is None:
            return None
        if self.mascara_clases is None:
            return self.imagen

        overlay = self.imagen.astype(np.float32).copy()
        for c in range(self.k_clases):
            hex_c = COLORES[c % len(COLORES)].lstrip("#")
            rgb_c = np.array(
                [int(hex_c[0:2], 16), int(hex_c[2:4], 16), int(hex_c[4:6], 16)],
                dtype=np.float32,
            )
            m = self.mascara_clases == c
            if np.any(m):
                overlay[m] = 0.55 * overlay[m] + 0.45 * rgb_c

        return np.clip(overlay, 0, 255).astype(np.uint8)

    def dibujar(self, titulo: str):
        ax = self.ax
        ax.clear()
        if self.imagen is not None:
            ax.imshow(self._construir_vista_segmentada())
        ax.axis("off")
        ax.set_title(titulo)

        if self.puntos_xy:
            pxs = [p[0] for p in self.puntos_xy]
            pys = [p[1] for p in self.puntos_xy]
            ax.scatter(pxs, pys, s=18, c="black", marker=".", alpha=0.8)

        if self.mascara_clases is not None:
            leyenda = []
            for c_idx in range(self.k_clases):
                color = COLORES[c_idx % len(COLORES)]
                area_px = int(np.sum(self.mascara_clases == c_idx))
                leyenda.append(
                    Line2D(
                        [0],
                        [0],
                        marker="s",
                        color="w",
                        label=f"{self._nombre_clase(c_idx)} ({area_px} px)",
                        markerfacecolor=color,
                        markeredgecolor="black",
                        markersize=10,
                    )
                )
            ax.legend(handles=leyenda, loc="upper right", frameon=True, fontsize=8)

        self.dibujar_espacio_color()
        self.dibujar_original()
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def dibujar_original(self):
        ax = self.ax_orig
        ax.clear()
        if self.imagen is not None:
            ax.imshow(self.imagen)
        ax.axis("off")
        ax.set_title("Imagen original")

    def dibujar_espacio_color(self):
        ax = self.ax3d
        ax.clear()
        ax.set_xlim(0, 255)
        ax.set_ylim(0, 255)
        ax.set_zlim(0, 255)
        ax.set_xlabel("R")
        ax.set_ylabel("G")
        ax.set_zlabel("B")
        ax.set_title("Espacio RGB y centroides de K clases")

        if self.X is None or len(self.X) == 0 or self.etiquetas_clases is None:
            return

        for c_idx in range(self.k_clases):
            mask = self.etiquetas_clases == c_idx
            if np.any(mask):
                ax.scatter(
                    self.X[mask, 0],
                    self.X[mask, 1],
                    self.X[mask, 2],
                    color=COLORES[c_idx % len(COLORES)],
                    s=22,
                    alpha=0.75,
                    edgecolors="black",
                    linewidths=0.3,
                    depthshade=False,
                )

        if self.centroides is not None:
            leyenda = []
            for c_idx, c in enumerate(self.centroides):
                color = COLORES[c_idx % len(COLORES)]
                ax.scatter(
                    [c[0]],
                    [c[1]],
                    [c[2]],
                    marker="*",
                    s=380,
                    color=color,
                    edgecolors="black",
                    linewidths=1.2,
                    depthshade=False,
                )
                leyenda.append(
                    Line2D(
                        [0],
                        [0],
                        marker="*",
                        color="w",
                        label=f"{self._nombre_clase(c_idx)} ({c[0]:.0f},{c[1]:.0f},{c[2]:.0f})",
                        markerfacecolor=color,
                        markeredgecolor="black",
                        markersize=12,
                    )
                )
            ax.legend(handles=leyenda, loc="upper left", frameon=True, fontsize=8)

    def reiniciar(self):
        if not self.fase_kmeans_lista or self.X_ventanas is None:
            messagebox.showwarning("Aviso", "Primero ejecuta '1. Colocar ventanas y ejecutar K-Means'.")
            return
        params = self.leer_parametros()
        if params is None:
            return
        _, w, k, _, _, _, _ = params
        self.detener()
        self.k_clases = k
        self.iteracion = 0
        self.terminado = False
        self.etiquetas_texto = {i: f"Clase {i + 1}" for i in range(k)}
        self._preparar_mascara_desde_kmeans(w)
        self.escribir("Expansión reiniciada desde el resultado de K-Means.")
        self.dibujar("Expansión reiniciada")
        self.estado.set("Reiniciado al estado inicial post-K-Means.")

    def _un_paso(self) -> bool:
        params = self.leer_parametros()
        if params is None:
            return True
        _, _, k, umbral, _, max_exp, tol = params
        self.k_clases = k

        adoptados, error = self._paso_expansion_clases(umbral)
        self.iteracion += 1

        tamanos = ", ".join(
            f"{self._nombre_clase(c)}={int(np.sum(self.mascara_clases == c))}px"
            for c in range(self.k_clases)
        ) if self.mascara_clases is not None else ""

        self.dibujar(f"Expansión paso {self.iteracion} (+{adoptados} px)")
        self.escribir(f"Paso {self.iteracion} | adoptados={adoptados} | err={error:.5f} | {tamanos}")
        self.estado.set(f"Paso {self.iteracion} | +{adoptados} px | {tamanos}")

        if adoptados == 0 and error <= tol:
            self.escribir("Expansión completada: no hay más vecinos que cumplan la semejanza.")
            self.estado.set("Expansión completa. Asigna etiquetas y guarda.")
            self.terminado = True
        elif self.iteracion >= max_exp:
            self.escribir("Máximo de pasos de expansión alcanzado.")
            self.estado.set("Máximo alcanzado. Asigna etiquetas y guarda.")
            self.terminado = True
        return self.terminado

    def _validar_listo(self) -> bool:
        if not self.fase_kmeans_lista or self.mascara_clases is None:
            messagebox.showwarning("Aviso", "Primero ejecuta '1. Colocar ventanas y ejecutar K-Means'.")
            return False
        if self.terminado:
            messagebox.showinfo("Aviso", "La expansión ya terminó. Puedes etiquetar/guardar o reiniciar.")
            return False
        return True

    def paso_manual(self):
        if self.corriendo or not self._validar_listo():
            return
        self._un_paso()

    def ejecutar_auto(self):
        if self.corriendo or not self._validar_listo():
            return
        self.corriendo = True
        self._tick()

    def _tick(self):
        if not self.corriendo:
            return
        if self._un_paso():
            self.corriendo = False
            return
        try:
            delay = max(0, int(self.var_delay.get()))
        except (ValueError, tk.TclError):
            delay = 200
        self.root.after(delay, self._tick)

    def detener(self):
        self.corriendo = False

    def probar_pixel_ventana(self):
        if self.imagen is None:
            messagebox.showwarning("Aviso", "Primero carga una imagen.")
            return
        w = int(self.var_ventana.get())
        coords_px = simpledialog.askstring(
            "Píxel a comparar",
            f"Imagen: {self.ancho}x{self.alto}\nIngresa coordenada x,y del píxel:",
            initialvalue=f"{self.ancho // 2},{self.alto // 2}",
            parent=self.root,
        )
        if not coords_px:
            return
        coords_win = simpledialog.askstring(
            "Ventana de referencia",
            f"Ingresa esquina superior x,y de la ventana {w}x{w}:",
            initialvalue="0,0",
            parent=self.root,
        )
        if not coords_win:
            return
        try:
            px_x, px_y = [int(v.strip()) for v in coords_px.split(",")]
            wn_x, wn_y = [int(v.strip()) for v in coords_win.split(",")]
        except ValueError:
            messagebox.showerror("Error", "Formato inválido. Usa 'x,y' con enteros.")
            return

        sem_pct, rgb_p, rgb_w = semejanza_pixel_a_ventana(
            self.imagen, px_y, px_x, wn_y, wn_x, w
        )
        msg = (
            f"Píxel ({px_x},{px_y}) RGB=({rgb_p[0]:.0f},{rgb_p[1]:.0f},{rgb_p[2]:.0f}) vs "
            f"Ventana {w}x{w} en ({wn_x},{wn_y}) RGB=({rgb_w[0]:.1f},{rgb_w[1]:.1f},{rgb_w[2]:.1f}) "
            f"-> Semejanza: {sem_pct:.2f}%"
        )
        self.escribir(msg)
        messagebox.showinfo("Semejanza píxel–ventana", msg)

    def etiquetar_clusters(self):
        if self.mascara_clases is None or self.centroides is None:
            messagebox.showwarning("Aviso", "Ejecuta K-Means previo y al menos un paso de expansión.")
            return

        total_px = float(np.sum(self.mascara_clases >= 0))
        for cid in range(self.k_clases):
            conteo = int(np.sum(self.mascara_clases == cid))
            pct = (conteo / max(1.0, total_px)) * 100.0
            c = self.centroides[cid]
            actual = self.etiquetas_texto.get(cid, f"Clase {cid + 1}")
            respuesta = simpledialog.askstring(
                "Etiquetar clase",
                f"Clase {cid + 1} | Área: {conteo} px ({pct:.1f}% asignados)\n"
                f"Centroide RGB: ({c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f})\n"
                f"Escribe etiqueta (ej. Mar, Cielo, Arena):",
                initialvalue=actual,
                parent=self.root,
            )
            if respuesta and respuesta.strip():
                self.etiquetas_texto[cid] = respuesta.strip()

        self.escribir(
            "Clases etiquetadas: "
            + ", ".join(f"C{i + 1}='{self._nombre_clase(i)}'" for i in range(self.k_clases))
        )
        self.dibujar(f"Paso {self.iteracion} (Etiquetado)")

    def guardar_todo(self):
        if self.X is None or self.etiquetas_clases is None or len(self.X) == 0 or self.ruta_actual is None:
            messagebox.showwarning("Aviso", "Ejecuta K-Means, expande y etiqueta antes de guardar.")
            return

        contexto = self.var_contexto.get().strip()
        if not contexto:
            messagebox.showwarning("Aviso", "Ingresa un nombre de carpeta/contexto (ej. Playa, Bosque, Tundra).")
            return

        w = int(self.var_ventana.get())
        carpeta_ctx = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", contexto)
        os.makedirs(carpeta_ctx, exist_ok=True)

        nombre_img = os.path.basename(self.ruta_actual)
        tallo, _ = os.path.splitext(nombre_img)
        destino_img = os.path.join(carpeta_ctx, nombre_img)
        if os.path.abspath(self.ruta_actual) != os.path.abspath(destino_img):
            shutil.copy2(self.ruta_actual, destino_img)

        ruta_txt = os.path.join(carpeta_ctx, f"{tallo}_w{w}.txt")
        guardar_dataset_txt(
            ruta_txt=ruta_txt,
            nombre_imagen=nombre_img,
            contexto=contexto,
            tam_ventana=w,
            X=self.X,
            etiquetas_cluster=self.etiquetas_clases,
            nombres_clases=self.etiquetas_texto,
        )

        self.escribir(f"Guardado en '{contexto}/': {nombre_img} y {os.path.basename(ruta_txt)}")
        messagebox.showinfo(
            "Guardado exitoso",
            f"Imagen y características guardadas en:\n{carpeta_ctx}\n\nArchivo: {os.path.basename(ruta_txt)}",
        )


if __name__ == "__main__":
    root = tk.Tk()
    Fase1DatasetApp(root)
    root.mainloop()