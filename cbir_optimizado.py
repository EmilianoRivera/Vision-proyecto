import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import cv2
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from core_vision import COLORES, WINDOW_SIZES, hablar_clase_ganadora
from cbir_motor import (
    DESCONOCIDO,
    N_BANDAS,
    NOMBRES_BANDAS,
    TAM_NORM,
    ModeloCBIR,
    bandas_de,
    construir_vocabulario,
    extraer_ventanas_rgb_con_varianza,
    histogramas_de_vector,
    leer_imagen_rgb,
    vector_escena,
)

EXTENSIONES_IMG = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
SUGERENCIAS_MATERIALES = (
    "Cielo liso (Baja Var)",
    "Nubes / Espuma (Alta Var)",
    "Agua calma (Baja Var)",
    "Mar con oleaje (Alta Var)",
    "Arena",
    "Vegetación / Bosque",
    "Roca / Tierra",
    "Sombra / Oscuro",
)
COLOR_OK = "#1b5e20"
COLOR_DESCONOCIDO = "#b71c1c"


class VentanaEtiquetadoVisual(tk.Toplevel):
    """Ventana modal para etiquetar los grupos (RGB medio, varianza RGB y posición vertical)."""

    def __init__(
        self,
        parent: tk.Tk,
        centroides_reales: np.ndarray,
        nombres_actuales: dict[int, str],
        ejemplos_por_cluster: dict[int, list[tuple[str, np.ndarray, np.ndarray]]],
        proporcion_vertical: dict[int, np.ndarray],
        on_guardar,
    ):
        super().__init__(parent)
        self.title("Etiquetado Visual (Color RGB + Varianza RGB)")
        self.geometry("1040x700")
        self.transient(parent)
        self.grab_set()

        self.on_guardar = on_guardar
        self.vars_nombres: dict[int, tk.StringVar] = {}
        self._refs_imagenes: list[tk.PhotoImage] = []

        ttk.Label(
            self,
            text=(
                "Cada grupo separa tanto el color RGB como su varianza local "
                "(baja varianza = liso, alta varianza = rugoso/oleaje/follaje):"
            ),
            font=("Segoe UI", 9, "bold"),
            padding=10,
        ).pack(fill=tk.X)

        contenedor = ttk.Frame(self)
        contenedor.pack(fill=tk.BOTH, expand=True, padx=10)

        canvas = tk.Canvas(contenedor, highlightthickness=0)
        scrollbar = ttk.Scrollbar(contenedor, orient="vertical", command=canvas.yview)
        self.frame_lista = ttk.Frame(canvas)

        self.frame_lista.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.frame_lista, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        def _on_mousewheel(event):
            if event.num == 4:
                canvas.yview_scroll(-1, "units")
            elif event.num == 5:
                canvas.yview_scroll(1, "units")
            else:
                canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        canvas.bind_all("<Button-4>", _on_mousewheel)
        canvas.bind_all("<Button-5>", _on_mousewheel)
        self.protocol("WM_DELETE_WINDOW", lambda: self._cerrar(canvas))

        for cid, cen in enumerate(centroides_reales):
            r, g, b = cen[0], cen[1], cen[2]
            var_media = float(np.mean(cen[3:] ** 2))
            props = proporcion_vertical.get(cid, np.full(N_BANDAS, 100.0 / N_BANDAS))
            txt_props = " / ".join(f"{p:.0f}% {n}" for p, n in zip(props, NOMBRES_BANDAS))

            card = ttk.LabelFrame(
                self.frame_lista,
                text=f"Grupo #{cid + 1}  |  RGB=({r:.0f},{g:.0f},{b:.0f})  |  Varianza RGB={var_media:.1f}  |  {txt_props}",
                padding=8,
            )
            card.pack(fill=tk.X, pady=6, padx=4)

            hex_color = f"#{int(round(r)):02x}{int(round(g)):02x}{int(round(b)):02x}"
            swatch = tk.Frame(card, width=85, height=85, bg=hex_color, relief="solid", bd=1)
            swatch.pack(side=tk.LEFT, padx=(4, 12))
            swatch.pack_propagate(False)

            frm_imgs = ttk.Frame(card)
            frm_imgs.pack(side=tk.LEFT, fill=tk.X, expand=True)

            ejemplos = ejemplos_por_cluster.get(cid, [])
            if not ejemplos:
                ttk.Label(frm_imgs, text="(Sin muestras suficientes)").pack(side=tk.LEFT)
            else:
                for ruta_img, xs_c, ys_c in ejemplos:
                    photo = self._generar_miniatura_marcada(ruta_img, xs_c, ys_c)
                    if photo is not None:
                        self._refs_imagenes.append(photo)
                        tk.Label(frm_imgs, image=photo, relief="groove", bd=1).pack(side=tk.LEFT, padx=4)

            frm_input = ttk.Frame(card)
            frm_input.pack(side=tk.RIGHT, padx=(12, 4))
            ttk.Label(frm_input, text="Etiqueta:").pack(anchor="w")
            var = tk.StringVar(value=nombres_actuales.get(cid, f"Grupo_{cid + 1}"))
            self.vars_nombres[cid] = var
            ttk.Combobox(frm_input, textvariable=var, values=SUGERENCIAS_MATERIALES, width=24).pack(pady=(4, 0))

        pie = ttk.Frame(self, padding=10)
        pie.pack(fill=tk.X)
        ttk.Button(pie, text="Guardar etiquetas", command=lambda: self._aplicar(canvas)).pack(side=tk.RIGHT, padx=4)
        ttk.Button(pie, text="Cancelar", command=lambda: self._cerrar(canvas)).pack(side=tk.RIGHT)

    def _generar_miniatura_marcada(
        self,
        ruta_img: str,
        xs_c: np.ndarray,
        ys_c: np.ndarray,
        ancho_thumb: int = 165,
        alto_thumb: int = 115,
    ) -> tk.PhotoImage | None:
        img_rgb = leer_imagen_rgb(ruta_img)  # normalizada: mismas coordenadas que xs_c / ys_c
        if img_rgb is None:
            return None
        h_orig, w_orig, _ = img_rgb.shape
        thumb_rgb = cv2.resize(img_rgb, (ancho_thumb, alto_thumb), interpolation=cv2.INTER_AREA)
        thumb_bgr = cv2.cvtColor(thumb_rgb, cv2.COLOR_RGB2BGR)

        for b in range(1, N_BANDAS):
            y_line = alto_thumb * b // N_BANDAS
            for x_line in range(0, ancho_thumb, 8):
                cv2.line(thumb_bgr, (x_line, y_line), (min(x_line + 4, ancho_thumb - 1), y_line), (0, 200, 255), 1)

        escala_x = ancho_thumb / max(w_orig, 1)
        escala_y = alto_thumb / max(h_orig, 1)
        for x, y in zip(xs_c, ys_c):
            cx = int(round(x * escala_x))
            cy = int(round(y * escala_y))
            cv2.rectangle(thumb_bgr, (cx - 4, cy - 4), (cx + 4, cy + 4), (0, 255, 255), 1)

        ok, buf = cv2.imencode(".png", thumb_bgr)
        if not ok:
            return None
        return tk.PhotoImage(data=buf.tobytes())

    def _cerrar(self, canvas: tk.Canvas):
        canvas.unbind_all("<MouseWheel>")
        canvas.unbind_all("<Button-4>")
        canvas.unbind_all("<Button-5>")
        self.destroy()

    def _aplicar(self, canvas: tk.Canvas):
        resultado: dict[int, str] = {}
        for cid, var in self.vars_nombres.items():
            txt = var.get().strip().replace("|", "/")
            resultado[cid] = txt if txt else f"Grupo_{cid + 1}"
        self._cerrar(canvas)
        self.on_guardar(resultado)


class CBIRSemanticoOptimoApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("CBIR - Media RGB + Varianza RGB + Bandas espaciales + Rechazo (DESCONOCIDO)")
        root.geometry("1560x900")

        self.carpeta_dataset = ""

        # Vocabulario (pasos A y B)
        self.voc = None
        self.nombres_conceptos: dict[int, str] = {}
        self.X_muestra_global: np.ndarray | None = None      # (N, 6) en unidades originales
        self.etiq_muestra_global: np.ndarray | None = None
        self.ejemplos_por_cluster: dict[int, list[tuple[str, np.ndarray, np.ndarray]]] = {}
        self.proporcion_vertical: dict[int, np.ndarray] = {}

        # Modelo indexado (paso C)
        self.modelo: ModeloCBIR | None = None

        self.img_prueba: np.ndarray | None = None

        self.var_dataset = tk.StringVar(value="(sin carpeta seleccionada)")
        self.var_ventana = tk.IntVar(value=5)
        self.var_puntos = tk.IntVar(value=600)
        self.var_k_conceptos = tk.IntVar(value=16)
        self.var_knn = tk.IntVar(value=5)
        self.var_percentil = tk.DoubleVar(value=97.0)
        self.var_tolerancia = tk.DoubleVar(value=1.30)
        self.var_resultado = tk.StringVar(value="Escena: ---")

        self._construir_ui()

    # ------------------------------------------------------------------ UI
    def _construir_ui(self):
        panel = ttk.Frame(self.root, padding=10)
        panel.pack(side=tk.LEFT, fill=tk.Y)

        frm1 = ttk.LabelFrame(panel, text="1. Configuración del Dataset", padding=8)
        frm1.pack(fill=tk.X, pady=(0, 8))

        ttk.Button(frm1, text="Seleccionar carpeta raíz (subcarpetas=escenas)", command=self.elegir_dataset).pack(fill=tk.X)
        ttk.Label(frm1, textvariable=self.var_dataset, wraplength=260, foreground="#444").pack(anchor="w", pady=(3, 6))

        grid = ttk.Frame(frm1)
        grid.pack(fill=tk.X)

        combo_w = ttk.Combobox(grid, values=[str(w) for w in WINDOW_SIZES], state="readonly", width=8)
        combo_w.set(str(self.var_ventana.get()))
        combo_w.bind("<<ComboboxSelected>>", lambda e: self.var_ventana.set(int(combo_w.get())))

        filas = [
            ("Tamaño ventana (w x w)", combo_w),
            ("Ventanas por imagen", ttk.Spinbox(grid, from_=100, to=5000, increment=100, width=10, textvariable=self.var_puntos)),
            ("Clusters RGB+Var (K)", ttk.Spinbox(grid, from_=3, to=24, width=10, textvariable=self.var_k_conceptos)),
        ]
        for i, (txt, widget) in enumerate(filas):
            ttk.Label(grid, text=txt).grid(row=i, column=0, sticky="w", pady=2)
            widget.grid(row=i, column=1, sticky="e", padx=(8, 0), pady=2)

        frm2 = ttk.LabelFrame(panel, text="2. Entrenamiento por Lote", padding=8)
        frm2.pack(fill=tk.X, pady=(0, 8))

        ttk.Button(frm2, text="A) Crear vocabulario (Media + Varianza RGB)", command=self.construir_vocabulario_global).pack(fill=tk.X, pady=2)
        ttk.Button(frm2, text="B) Nombrar grupos con imágenes", command=self.etiquetar_conceptos_globales).pack(fill=tk.X, pady=2)
        ttk.Button(frm2, text="C) Indexar dataset (vectores) y .txt", command=self.procesar_lote_dataset).pack(fill=tk.X, pady=2)
        ttk.Button(frm2, text="D) Evaluar precisión (leave-one-out)", command=self.evaluar).pack(fill=tk.X, pady=2)

        frm3 = ttk.LabelFrame(panel, text="3. Clasificar Imagen Nueva", padding=8)
        frm3.pack(fill=tk.X, pady=(0, 8))

        grid3 = ttk.Frame(frm3)
        grid3.pack(fill=tk.X)
        filas3 = [
            ("Vecinos K (K-NN)", ttk.Spinbox(grid3, from_=1, to=25, width=10, textvariable=self.var_knn)),
            ("Percentil de rechazo", ttk.Spinbox(grid3, from_=80, to=100, increment=1, width=10, textvariable=self.var_percentil)),
            ("Tolerancia (x)", ttk.Spinbox(grid3, from_=0.8, to=3.0, increment=0.05, width=10, textvariable=self.var_tolerancia)),
        ]
        for i, (txt, widget) in enumerate(filas3):
            ttk.Label(grid3, text=txt).grid(row=i, column=0, sticky="w", pady=2)
            widget.grid(row=i, column=1, sticky="e", padx=(8, 0), pady=2)

        ttk.Button(frm3, text="Cargar imagen y clasificar (K-NN + Voz)", command=self.cargar_y_clasificar).pack(fill=tk.X, pady=(6, 2))

        self.lbl_resultado = ttk.Label(
            panel,
            textvariable=self.var_resultado,
            font=("Segoe UI", 12, "bold"),
            foreground=COLOR_OK,
            relief="groove",
            padding=6,
            anchor="center",
        )
        self.lbl_resultado.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(panel, text="Composición RGB + Varianza y registro").pack(anchor="w")
        caja = ttk.Frame(panel)
        caja.pack(fill=tk.BOTH, expand=True)
        self.log = tk.Text(caja, width=44, height=14, state="disabled", font=("Consolas", 9))
        sb = ttk.Scrollbar(caja, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        self.log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        derecha = ttk.Frame(self.root)
        derecha.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.fig = Figure(figsize=(12, 7.8))
        self.ax_img = self.fig.add_subplot(2, 3, 1)
        self.ax_3d = self.fig.add_subplot(2, 3, 2, projection="3d")
        self.ax_vec = self.fig.add_subplot(2, 3, 3)
        self.axes_top3 = [
            self.fig.add_subplot(2, 3, 4),
            self.fig.add_subplot(2, 3, 5),
            self.fig.add_subplot(2, 3, 6),
        ]
        for ax in [self.ax_img] + self.axes_top3:
            ax.axis("off")

        self.canvas = FigureCanvasTkAgg(self.fig, master=derecha)
        NavigationToolbar2Tk(self.canvas, derecha).update()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.estado = tk.StringVar(value="Selecciona la carpeta raíz con las subcarpetas de escenas.")
        ttk.Label(self.root, textvariable=self.estado, relief="sunken", anchor="w").pack(side=tk.BOTTOM, fill=tk.X)

    def escribir(self, texto: str, limpiar: bool = False):
        self.log.configure(state="normal")
        if limpiar:
            self.log.delete("1.0", tk.END)
        self.log.insert(tk.END, texto + "\n")
        self.log.see(tk.END)
        self.log.configure(state="disabled")
        self.root.update_idletasks()

    # ------------------------------------------------------------- dataset
    def elegir_dataset(self):
        carpeta = filedialog.askdirectory(title="Selecciona la carpeta raíz del dataset")
        if not carpeta:
            return
        self.carpeta_dataset = carpeta
        self.var_dataset.set(os.path.basename(carpeta))
        self.voc = None
        self.modelo = None
        self.escribir(f"Dataset seleccionado: {carpeta}", limpiar=True)
        self.estado.set("Presiona 'A) Crear vocabulario (Media + Varianza RGB)'.")

    def _listar_imagenes_dataset(self) -> list[tuple[str, str]]:
        pares: list[tuple[str, str]] = []
        for sub in sorted(os.listdir(self.carpeta_dataset)):
            ruta_sub = os.path.join(self.carpeta_dataset, sub)
            if not os.path.isdir(ruta_sub):
                continue
            for arch in sorted(os.listdir(ruta_sub)):
                if arch.lower().endswith(EXTENSIONES_IMG):
                    pares.append((sub, os.path.join(ruta_sub, arch)))
        return pares

    # ---------------------------------------------------------- A) vocabulario
    def construir_vocabulario_global(self):
        if not self.carpeta_dataset or not os.path.isdir(self.carpeta_dataset):
            messagebox.showwarning("Aviso", "Primero selecciona la carpeta raíz del dataset.")
            return

        pares = self._listar_imagenes_dataset()
        if len(pares) < 2:
            messagebox.showerror("Error", "No se encontraron imágenes en subcarpetas.")
            return

        w = int(self.var_ventana.get())
        k = int(self.var_k_conceptos.get())
        if w == 1:
            self.escribir("Nota: con ventana 1x1 la varianza es 0. Usa 3x3, 5x5 o 7x7.", limpiar=True)
        else:
            self.escribir(f"Calculando Media + Varianza RGB en {len(pares)} imágenes (ventana {w}x{w})...", limpiar=True)
        self.estado.set("Extrayendo Media y Varianza RGB globales...")

        # El vocabulario cambia -> el índice anterior queda inválido
        self.modelo = None

        rng = np.random.default_rng(42)
        alto_norm = TAM_NORM[1]
        muestras, rutas_m, xs_m, ys_m = [], [], [], []

        for i, (_, ruta) in enumerate(pares):
            img = leer_imagen_rgb(ruta)
            if img is None:
                continue
            X_img, xs_img, ys_img = extraer_ventanas_rgb_con_varianza(img, tam_ventana=w, n_puntos=150)
            muestras.append(X_img)
            rutas_m.extend([ruta] * len(X_img))
            xs_m.append(xs_img)
            ys_m.append(ys_img)
            if (i + 1) % 50 == 0:
                self.estado.set(f"Extrayendo muestras... {i + 1}/{len(pares)}")
                self.root.update_idletasks()

        X_total = np.vstack(muestras)
        xs_total = np.concatenate(xs_m)
        ys_total = np.concatenate(ys_m)
        rutas_arr = np.array(rutas_m)

        if len(X_total) > 30000:
            idx = rng.choice(len(X_total), size=30000, replace=False)
            X_total, xs_total, ys_total, rutas_arr = X_total[idx], xs_total[idx], ys_total[idx], rutas_arr[idx]

        self.estado.set("Ejecutando K-Means++ (3 reinicios)...")
        self.root.update_idletasks()
        voc, etiquetas = construir_vocabulario(X_total, k=k)

        self.voc = voc
        self.X_muestra_global = X_total
        self.etiq_muestra_global = etiquetas
        k = voc.k
        self.nombres_conceptos = {i: f"Grupo_{i + 1}" for i in range(k)}

        bandas_total = bandas_de(ys_total, alto_norm)
        self.ejemplos_por_cluster = {}
        self.proporcion_vertical = {}
        for cid in range(k):
            mask_c = etiquetas == cid
            if not np.any(mask_c):
                self.ejemplos_por_cluster[cid] = []
                self.proporcion_vertical[cid] = np.full(N_BANDAS, 100.0 / N_BANDAS)
                continue

            cuentas_b = np.bincount(bandas_total[mask_c], minlength=N_BANDAS).astype(np.float64)
            self.proporcion_vertical[cid] = cuentas_b / cuentas_b.sum() * 100.0

            rutas_c = rutas_arr[mask_c]
            xs_c = xs_total[mask_c]
            ys_c = ys_total[mask_c]
            rutas_unicas, conteos = np.unique(rutas_c, return_counts=True)
            top_rutas = rutas_unicas[np.argsort(conteos)[::-1][:3]]
            self.ejemplos_por_cluster[cid] = [
                (str(r), xs_c[rutas_c == r], ys_c[rutas_c == r]) for r in top_rutas
            ]

        self.escribir("Vocabulario 6D listo (Media RGB + Varianza RGB, estandarizado):")
        reales = voc.centroides_reales()
        for c in range(k):
            r, g, b = reales[c, :3]
            var_m = float(np.mean(reales[c, 3:] ** 2))
            ps, pm, pi = self.proporcion_vertical[c]
            self.escribir(f"  C{c + 1}: RGB=({r:.0f},{g:.0f},{b:.0f}) | Var={var_m:.0f} [{ps:.0f}/{pm:.0f}/{pi:.0f}% S/M/I]")

        self._dibujar_espacio_global()
        self.estado.set("Vocabulario listo. Presiona 'B) Nombrar grupos con imágenes'.")

    # ------------------------------------------------------------ B) etiquetas
    def etiquetar_conceptos_globales(self):
        if self.voc is None:
            messagebox.showwarning("Aviso", "Primero ejecuta 'A) Crear vocabulario (Media + Varianza RGB)'.")
            return

        reales = self.voc.centroides_reales()

        def _guardar_desde_modal(nuevos_nombres: dict[int, str]):
            self.nombres_conceptos = nuevos_nombres
            self._dibujar_espacio_global()
            self.escribir("Grupos etiquetados:")
            for cid, nombre in self.nombres_conceptos.items():
                r, g, b = reales[cid, :3]
                var_m = float(np.mean(reales[cid, 3:] ** 2))
                self.escribir(f"  C{cid + 1} -> {nombre} [RGB=({r:.0f},{g:.0f},{b:.0f}), Var={var_m:.0f}]")
            self.estado.set("Etiquetas guardadas. Ahora presiona 'C) Indexar dataset (vectores) y .txt'.")

        VentanaEtiquetadoVisual(
            parent=self.root,
            centroides_reales=reales,
            nombres_actuales=self.nombres_conceptos,
            ejemplos_por_cluster=self.ejemplos_por_cluster,
            proporcion_vertical=self.proporcion_vertical,
            on_guardar=_guardar_desde_modal,
        )

    # ------------------------------------------------------------- C) indexar
    def procesar_lote_dataset(self):
        if self.voc is None:
            messagebox.showwarning("Aviso", "Primero ejecuta 'A) Crear vocabulario (Media + Varianza RGB)'.")
            return

        pares = self._listar_imagenes_dataset()
        w = int(self.var_ventana.get())
        n_puntos = int(self.var_puntos.get())
        k = self.voc.k
        alto_norm = TAM_NORM[1]

        self.escribir(f"Indexando {len(pares)} imágenes (ventana {w}x{w}, {n_puntos} ventanas)...", limpiar=True)
        self.estado.set("Procesando lote de imágenes...")

        vectores, escenas, rutas, errs = [], [], [], []
        for i, (escena, ruta) in enumerate(pares):
            img = leer_imagen_rgb(ruta)
            if img is None:
                continue
            X_img, _, ys_img = extraer_ventanas_rgb_con_varianza(img, tam_ventana=w, n_puntos=n_puntos)
            vec, _, err = vector_escena(X_img, ys_img, alto_norm, self.voc)
            vectores.append(vec)
            escenas.append(escena)
            rutas.append(ruta)
            errs.append(err)
            if (i + 1) % 50 == 0:
                self.estado.set(f"Indexando... {i + 1}/{len(pares)}")
                self.root.update_idletasks()

        if len(vectores) < 2:
            messagebox.showerror("Error", "No se pudieron leer suficientes imágenes.")
            return

        matriz = np.array(vectores, dtype=np.float64)
        self.modelo = ModeloCBIR(
            voc=self.voc,
            matriz=matriz,
            etiquetas=escenas,
            rutas=rutas,
            errs_cuant=np.array(errs),
            tam_ventana=w,
            n_puntos=n_puntos,
        )

        ruta_txt = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"dataset_rgb_var_w{w}.txt")
        reales = self.voc.centroides_reales()
        cols = "|".join(
            f"{banda}_{self.nombres_conceptos[i]}" for banda in NOMBRES_BANDAS for i in range(k)
        )
        with open(ruta_txt, "w", encoding="utf-8") as f:
            f.write(f"# caracteristicas: raiz(hist) MEDIA_RGB + VARIANZA_RGB por {N_BANDAS} bandas | ventana: {w}x{w}\n")
            for cid in range(k):
                r, g, b = reales[cid, :3]
                vr, vg, vb = reales[cid, 3:] ** 2
                f.write(
                    f"# C{cid + 1} ({self.nombres_conceptos[cid]}): "
                    f"RGB=({r:.2f},{g:.2f},{b:.2f}) | Var_RGB=({vr:.2f},{vg:.2f},{vb:.2f})\n"
                )
            f.write(f"# columnas: escena|imagen|{cols}\n")
            for esc, r_img, vec in zip(escenas, rutas, matriz):
                vals = "|".join(f"{v:.4f}" for v in vec)
                f.write(f"{esc}|{os.path.basename(r_img)}|{vals}\n")

        self.escribir(f"¡Listo! {len(escenas)} imágenes en matriz {matriz.shape}.")
        self.escribir(f"Guardado en: {os.path.basename(ruta_txt)}")
        self.evaluar(limpiar=False)
        self.estado.set("Dataset indexado. Ya puedes clasificar imágenes nuevas.")

    # ------------------------------------------------------------ D) evaluar
    def evaluar(self, limpiar: bool = True):
        if self.modelo is None:
            messagebox.showwarning("Aviso", "Primero indexa el dataset (paso C).")
            return

        k_nn = int(self.var_knn.get())
        perc = float(self.var_percentil.get())
        tol = float(self.var_tolerancia.get())
        r = self.modelo.evaluar_loo(k_nn, perc, tol)

        self.escribir("--- Evaluación leave-one-out ---", limpiar=limpiar)
        self.escribir(f"Exactitud global: {r['exactitud'] * 100:.1f}%  (K={k_nn})")
        for clase, (ok, tot) in r["por_clase"].items():
            self.escribir(f"  {clase}: {ok}/{tot} ({100.0 * ok / max(tot, 1):.0f}%)")
        if r["confusiones"]:
            self.escribir("Confusiones más frecuentes (real -> predicha):")
            for (real, pred), n in r["confusiones"][:6]:
                self.escribir(f"  {real} -> {pred}: {n}")
        self.escribir(
            f"Rechazo sobre el propio dataset: {r['tasa_rechazo_dataset'] * 100:.1f}% "
            f"(umbral vecinos={r['umbral_knn']:.3f}, cuant.={r['umbral_cuant']:.3f})"
        )

    # --------------------------------------------------------- clasificación
    def cargar_y_clasificar(self):
        if self.modelo is None:
            messagebox.showwarning("Aviso", "Primero indexa el dataset en el paso 2 (A, B y C).")
            return

        ruta = filedialog.askopenfilename(
            title="Selecciona una imagen de prueba",
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("Todos", "*.*")],
        )
        if not ruta:
            return

        img = leer_imagen_rgb(ruta)
        if img is None:
            messagebox.showerror("Error", "No se pudo leer la imagen.")
            return
        self.img_prueba = img

        m = self.modelo
        k_nn = int(self.var_knn.get())
        perc = float(self.var_percentil.get())
        tol = float(self.var_tolerancia.get())
        k = m.voc.k

        # Se usan SIEMPRE los parámetros con los que se indexó el dataset
        X_test, xs, ys = extraer_ventanas_rgb_con_varianza(img, m.w, m.n_puntos)
        vec, etiq_px, err = vector_escena(X_test, ys, img.shape[0], m.voc)
        res = m.clasificar(vec, err, k_nn, perc, tol)

        hist = histogramas_de_vector(vec)
        nombre = lambda i: self.nombres_conceptos.get(i, f"Grupo_{i + 1}")

        if res.desconocido:
            self.var_resultado.set("ESCENA: DESCONOCIDA")
            self.lbl_resultado.configure(foreground=COLOR_DESCONOCIDO)
        else:
            self.var_resultado.set(f"ESCENA: {res.final.upper()}")
            self.lbl_resultado.configure(foreground=COLOR_OK)

        self.escribir(f"Consulta: {os.path.basename(ruta)}", limpiar=True)
        self.escribir(f"(parámetros del modelo: ventana {m.w}x{m.w}, {m.n_puntos} ventanas)")
        for b, nom_b in enumerate(NOMBRES_BANDAS):
            self.escribir(f"BANDA {nom_b.upper()}:")
            for idx_c in np.argsort(hist[b])[::-1]:
                if hist[b, idx_c] > 0.03:
                    self.escribir(f"  - {nombre(idx_c)}: {hist[b, idx_c] * 100:.1f}%")

        if res.desconocido:
            self.escribir("\nRESULTADO: DESCONOCIDA (no pertenece al dataset)")
            for motivo in res.motivos:
                self.escribir(f"  * {motivo}")
            self.escribir(f"  Más parecida: {res.clase_votada} (confianza {res.confianza * 100:.0f}%)")
        else:
            self.escribir(f"\nClasificación K-NN -> {res.final.upper()} (confianza {res.confianza * 100:.0f}%)")
            self.escribir(f"  dist. vecinos {res.score_knn:.3f}/{res.umbral_knn:.3f} | cuant. {res.err_cuant:.3f}/{res.umbral_cuant:.3f}")

        for rank, idx_db in enumerate(res.idx_vecinos[:3], start=1):
            self.escribir(f"  #{rank} {m.etiquetas[idx_db]} (dist={res.dists_vecinos[rank - 1]:.4f})")

        self._dibujar_consulta(xs, ys, etiq_px, hist, res)
        hablar_clase_ganadora("escena desconocida" if res.desconocido else res.final)

    # --------------------------------------------------------------- gráficas
    def _dibujar_espacio_global(self):
        if self.voc is None or self.X_muestra_global is None:
            return
        reales = self.voc.centroides_reales()
        ax = self.ax_3d
        ax.clear()
        ax.set_xlim(0, 255)
        ax.set_ylim(0, 255)
        ax.set_zlim(0, 255)
        ax.set_xlabel("R")
        ax.set_ylabel("G")
        ax.set_zlabel("B")
        ax.set_title("Centroides RGB (agrupados con Media + Varianza)")

        idx = np.linspace(0, len(self.X_muestra_global) - 1, min(1500, len(self.X_muestra_global)), dtype=int)
        X_sub = self.X_muestra_global[idx]
        e_sub = self.etiq_muestra_global[idx]

        handles = []
        for c, cen in enumerate(reales):
            color = COLORES[c % len(COLORES)]
            m = e_sub == c
            if np.any(m):
                ax.scatter(X_sub[m, 0], X_sub[m, 1], X_sub[m, 2], color=color, s=10, alpha=0.5, depthshade=False)
            ax.scatter([cen[0]], [cen[1]], [cen[2]], marker="*", s=260, color=color, edgecolors="black", depthshade=False)
            handles.append(
                Line2D([0], [0], marker="*", color="w", label=self.nombres_conceptos[c],
                       markerfacecolor=color, markeredgecolor="black", markersize=10)
            )
        ax.legend(handles=handles, loc="upper left", fontsize=7)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def _dibujar_consulta(self, xs, ys, etiq_px, hist, res):
        m = self.modelo
        k = m.voc.k

        self.ax_img.clear()
        self.ax_img.imshow(self.img_prueba)
        h_img, w_img, _ = self.img_prueba.shape
        for b in range(1, N_BANDAS):
            self.ax_img.axhline(h_img * b / N_BANDAS, color="yellow", linestyle="--", linewidth=1.2)
        for c in range(k):
            mk = etiq_px == c
            if np.any(mk):
                self.ax_img.scatter(xs[mk], ys[mk], color=COLORES[c % len(COLORES)], s=12, alpha=0.75)
        self.ax_img.set_xlim(0, w_img)
        self.ax_img.set_ylim(h_img, 0)
        if res.desconocido:
            self.ax_img.set_title(f"Consulta -> {DESCONOCIDO}", fontweight="bold", color=COLOR_DESCONOCIDO)
        else:
            self.ax_img.set_title(f"Consulta -> {res.final.upper()}", fontweight="bold")
        self.ax_img.axis("off")

        self.ax_vec.clear()
        x = np.arange(k)
        ancho = 0.8 / N_BANDAS
        colores_b = ("#81d4fa", "#29b6f6", "#01579b")
        for b in range(N_BANDAS):
            self.ax_vec.bar(
                x + (b - (N_BANDAS - 1) / 2) * ancho, hist[b] * 100.0, width=ancho,
                label=NOMBRES_BANDAS[b], color=colores_b[b % len(colores_b)], edgecolor="black",
            )
        self.ax_vec.set_xticks(x)
        self.ax_vec.set_xticklabels([self.nombres_conceptos.get(i, f"Grupo_{i + 1}") for i in x], rotation=35, ha="right", fontsize=7)
        self.ax_vec.set_ylabel("% en cada banda")
        self.ax_vec.set_title("Vector RGB + Varianza por bandas")
        self.ax_vec.legend(fontsize=7.5)

        for rank, ax_sim in enumerate(self.axes_top3):
            ax_sim.clear()
            ax_sim.axis("off")
            if rank < len(res.idx_vecinos):
                idx_db = res.idx_vecinos[rank]
                img_s = leer_imagen_rgb(m.rutas[idx_db], normalizar=False)
                if img_s is not None:
                    ax_sim.imshow(img_s)
                ax_sim.set_title(f"Top #{rank + 1}: {m.etiquetas[idx_db]}\n(dist={res.dists_vecinos[rank]:.4f})", fontsize=9)

        self.fig.tight_layout()
        self.canvas.draw_idle()


if __name__ == "__main__":
    root = tk.Tk()
    CBIRSemanticoOptimoApp(root)
    root.mainloop()
