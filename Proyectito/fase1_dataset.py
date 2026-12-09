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
    WINDOW_SIZES,
    extraer_ventanas_rgb,
    guardar_dataset_txt,
    paso_kmeans,
)


class Fase1DatasetApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Fase 1 - Generación de Dataset (Ventanas + K-Means)")
        root.geometry("1520x940")

        self.imagen = None
        self.ruta_actual = None
        self.alto = self.ancho = 0
        self.xs = self.ys = None
        self.X = None
        self.centroides = None
        self.etiquetas = None
        self.etiquetas_texto: dict[int, str] = {}
        self.k = 0
        self.iteracion = 0
        self.corriendo = False
        self.terminado = False

        self.var_muestras = tk.IntVar(value=120)
        self.var_ventana = tk.IntVar(value=5)
        self.var_clases = tk.IntVar(value=3)
        self.var_iter = tk.IntVar(value=100)
        self.var_tol = tk.StringVar(value="1e-4")
        self.var_delay = tk.IntVar(value=400)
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
        ttk.Label(panel, textvariable=self.var_ruta, wraplength=220, foreground="#555").pack(
            anchor="w", pady=(2, 8)
        )

        form = ttk.LabelFrame(panel, text="Parámetros de ventana y K-Means", padding=8)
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
            ("Tamaño ventana (w x w)", combo_vent),
            ("Ventanas a extraer", ttk.Spinbox(form, from_=5, to=5000, increment=10, width=10, textvariable=self.var_muestras)),
            ("Número de clusters (K)", ttk.Spinbox(form, from_=1, to=10, width=10, textvariable=self.var_clases)),
            ("Máx. iteraciones", ttk.Spinbox(form, from_=1, to=1000, width=10, textvariable=self.var_iter)),
            ("Tolerancia", ttk.Entry(form, width=12, textvariable=self.var_tol)),
            ("Pausa animación (ms)", ttk.Spinbox(form, from_=0, to=5000, increment=100, width=10, textvariable=self.var_delay)),
        ]
        for i, (txt, widget) in enumerate(filas):
            ttk.Label(form, text=txt).grid(row=i, column=0, sticky="w", pady=2)
            widget.grid(row=i, column=1, sticky="e", padx=(8, 0), pady=2)

        acciones = ttk.LabelFrame(panel, text="Ejecución K-Means", padding=8)
        acciones.pack(fill=tk.X, pady=8)

        ttk.Button(acciones, text="1. Extraer ventanas e iniciar", command=self.generar_ventanas).pack(fill=tk.X, pady=2)
        ttk.Button(acciones, text="Siguiente iteración", command=self.paso_manual).pack(fill=tk.X, pady=2)
        ttk.Button(acciones, text="Ejecutar automático", command=self.ejecutar_auto).pack(fill=tk.X, pady=2)
        ttk.Button(acciones, text="Detener", command=self.detener).pack(fill=tk.X, pady=2)
        ttk.Button(acciones, text="Reiniciar centroides", command=self.reiniciar).pack(fill=tk.X, pady=2)

        guardar_box = ttk.LabelFrame(panel, text="Etiquetado y guardado (.txt)", padding=8)
        guardar_box.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(guardar_box, text="Carpeta / Contexto (ej. Playa):").pack(anchor="w")
        ttk.Entry(guardar_box, textvariable=self.var_contexto).pack(fill=tk.X, pady=(2, 6))

        ttk.Button(guardar_box, text="2. Asignar etiquetas a clusters", command=self.etiquetar_clusters).pack(
            fill=tk.X, pady=2
        )
        ttk.Button(guardar_box, text="3. Guardar imagen y .txt", command=self.guardar_todo).pack(
            fill=tk.X, pady=2
        )

        ttk.Label(panel, text="Registro").pack(anchor="w")
        caja = ttk.Frame(panel)
        caja.pack(fill=tk.BOTH, expand=True)
        self.log = tk.Text(caja, width=34, height=10, state="disabled", font=("Consolas", 9))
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
        self.xs = self.ys = self.X = None
        self.centroides = self.etiquetas = None
        self.etiquetas_texto.clear()
        self.limpiar_log()
        self.escribir(f"Imagen: {self.ancho} x {self.alto} px")
        self.dibujar("Imagen cargada")
        self.estado.set("Imagen cargada. Selecciona ventana, K y extrae ventanas.")

    def leer_parametros(self):
        try:
            w = int(self.var_ventana.get())
            n = int(self.var_muestras.get())
            k = int(self.var_clases.get())
            it = int(self.var_iter.get())
            tol = float(self.var_tol.get())
        except (ValueError, tk.TclError):
            messagebox.showerror("Error", "Revisa que los parámetros sean válidos.")
            return None
        if w not in WINDOW_SIZES or n < 1 or k < 1 or it < 1 or tol < 0:
            messagebox.showerror("Error", "Parámetros fuera de rango.")
            return None
        if k > n:
            messagebox.showerror("Error", "K no puede ser mayor que el número de ventanas.")
            return None
        return w, n, k, it, tol

    def _nombre_clase(self, cid: int) -> str:
        return self.etiquetas_texto.get(cid, f"Cluster {cid + 1}")

    def dibujar(self, titulo: str, etiquetas=None):
        w = int(self.var_ventana.get())
        ax = self.ax
        ax.clear()
        if self.imagen is not None:
            ax.imshow(self.imagen)
        ax.axis("off")
        ax.set_title(titulo)

        if self.xs is not None:
            marker_size = max(25.0, float(w * w) * 1.4)
            if etiquetas is None:
                ax.scatter(
                    self.xs,
                    self.ys,
                    s=marker_size,
                    marker="s",
                    c="red",
                    alpha=0.75,
                    edgecolors="black",
                    linewidths=0.6,
                )
            else:
                leyenda = []
                for c_idx in range(self.k):
                    color = COLORES[c_idx % len(COLORES)]
                    mask = etiquetas == c_idx
                    if np.any(mask):
                        ax.scatter(
                            self.xs[mask],
                            self.ys[mask],
                            color=color,
                            s=marker_size,
                            marker="s",
                            alpha=0.8,
                            edgecolors="black",
                            linewidths=0.6,
                        )
                    etq = self._nombre_clase(c_idx)
                    leyenda.append(
                        Line2D(
                            [0],
                            [0],
                            marker="s",
                            color="w",
                            label=f"{etq} ({int(mask.sum())})",
                            markerfacecolor=color,
                            markeredgecolor="black",
                            markersize=10,
                        )
                    )
                ax.legend(handles=leyenda, loc="upper right", frameon=True)

        self.dibujar_espacio_color(etiquetas)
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

    def dibujar_espacio_color(self, etiquetas=None):
        ax = self.ax3d
        ax.clear()
        ax.set_xlim(0, 255)
        ax.set_ylim(0, 255)
        ax.set_zlim(0, 255)
        ax.set_xlabel("R")
        ax.set_ylabel("G")
        ax.set_zlabel("B")
        ax.set_title("Espacio RGB (Promedio por ventana)")

        if self.X is None:
            return

        X = self.X
        if etiquetas is None:
            ax.scatter(
                X[:, 0],
                X[:, 1],
                X[:, 2],
                c=np.clip(X / 255.0, 0.0, 1.0),
                s=30,
                edgecolors="black",
                linewidths=0.4,
                depthshade=False,
            )
        else:
            for c_idx in range(self.k):
                mask = etiquetas == c_idx
                if np.any(mask):
                    ax.scatter(
                        X[mask, 0],
                        X[mask, 1],
                        X[mask, 2],
                        color=COLORES[c_idx % len(COLORES)],
                        s=30,
                        alpha=0.85,
                        edgecolors="black",
                        linewidths=0.4,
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
                        markersize=13,
                    )
                )
            ax.legend(handles=leyenda, loc="upper left", frameon=True, fontsize=8)

    def generar_ventanas(self):
        if self.imagen is None:
            messagebox.showwarning("Aviso", "Primero carga una imagen.")
            return
        params = self.leer_parametros()
        if params is None:
            return
        w, n, k, _, _ = params
        self.detener()

        try:
            self.X, self.xs, self.ys = extraer_ventanas_rgb(self.imagen, w, max_muestras=n)
        except ValueError as exc:
            messagebox.showerror("Error", str(exc))
            return

        self.k = k
        self.etiquetas_texto = {i: f"Cluster_{i + 1}" for i in range(k)}
        self.limpiar_log()
        self.escribir(f"{len(self.X)} ventanas de {w}x{w} extraídas, K={k}.")
        self._inicializar_centroides()
        self.dibujar(f"Ventanas {w}x{w} extraídas")
        self.estado.set("Ventanas listas. Ejecuta K-Means y luego asigna etiquetas.")

    def _inicializar_centroides(self):
        self.centroides = self.X[: self.k].copy()
        self.etiquetas = None
        self.iteracion = 0
        self.terminado = False
        for i, c in enumerate(self.centroides):
            self.escribir(f"Centroide {i + 1}: RGB=({c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f})")

    def reiniciar(self):
        if self.X is None:
            messagebox.showwarning("Aviso", "Primero extrae las ventanas.")
            return
        params = self.leer_parametros()
        if params is None:
            return
        self.detener()
        self.k = params[2]
        self.etiquetas_texto = {i: f"Cluster_{i + 1}" for i in range(self.k)}
        self.limpiar_log()
        self._inicializar_centroides()
        self.dibujar("Centroides reiniciados")
        self.estado.set("Reiniciado con las mismas ventanas.")

    def _un_paso(self) -> bool:
        params = self.leer_parametros()
        if params is None:
            return True
        _, _, _, max_iter, tol = params

        self.etiquetas, nuevos, error = paso_kmeans(self.X, self.centroides)
        self.centroides = nuevos
        self.iteracion += 1

        self.dibujar(f"Iteración {self.iteracion}", self.etiquetas)
        self.escribir(f"Iteración {self.iteracion}, Error: {error:.6f}")
        self.estado.set(f"Iteración {self.iteracion} | error = {error:.6f}")

        if error < tol:
            self.escribir("Convergió.")
            self.estado.set(f"Convergió en iteración {self.iteracion}. Asigna etiquetas a los clusters.")
            self.terminado = True
        elif self.iteracion >= max_iter:
            self.escribir("Máximo de iteraciones alcanzado.")
            self.estado.set("Máximo alcanzado. Asigna etiquetas a los clusters.")
            self.terminado = True
        return self.terminado

    def _validar_listo(self) -> bool:
        if self.X is None:
            messagebox.showwarning("Aviso", "Primero extrae las ventanas.")
            return False
        if self.terminado:
            messagebox.showinfo("Aviso", "K-Means ya terminó. Puedes etiquetar/guardar o reiniciar.")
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
            delay = 400
        self.root.after(delay, self._tick)

    def detener(self):
        self.corriendo = False

    def etiquetar_clusters(self):
        if self.etiquetas is None or self.centroides is None:
            messagebox.showwarning("Aviso", "Ejecuta al menos una iteración de K-Means primero.")
            return

        total = float(len(self.etiquetas))
        for cid in range(self.k):
            conteo = int(np.sum(self.etiquetas == cid))
            pct = (conteo / total) * 100.0
            c = self.centroides[cid]
            actual = self.etiquetas_texto.get(cid, f"Clase_{cid + 1}")
            respuesta = simpledialog.askstring(
                "Etiquetar cluster",
                f"Cluster {cid + 1} ({conteo} ventanas, {pct:.1f}%)\n"
                f"RGB promedio: ({c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f})\n"
                f"Escribe etiqueta (ej. Mar, Cielo, Arena):",
                initialvalue=actual,
                parent=self.root,
            )
            if respuesta and respuesta.strip():
                self.etiquetas_texto[cid] = respuesta.strip()

        self.escribir("Etiquetas asignadas: " + ", ".join(
            f"C{i + 1}='{self._nombre_clase(i)}'" for i in range(self.k)
        ))
        self.dibujar(f"Iteración {self.iteracion} (Etiquetado)", self.etiquetas)

    def guardar_todo(self):
        if self.X is None or self.etiquetas is None or self.ruta_actual is None:
            messagebox.showwarning("Aviso", "Genera ventanas, ejecuta K-Means y etiqueta antes de guardar.")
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
            etiquetas_cluster=self.etiquetas,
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