import glob
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import cv2
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from core_vision import (
    WINDOW_SIZES,
    cargar_dataset_txt,
    extraer_ventanas_rgb,
    hablar_clase_ganadora,
    knn_clasificar_desde_cero,
)


class Fase2KnnApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Fase 2 - Evaluación de Imagen Completa con K-NN y TTS")
        root.geometry("1440x880")

        self.imagen_rgb = None
        self.ruta_prueba = None

        self.var_ruta = tk.StringVar(value="(sin imagen de prueba)")
        self.var_ventana = tk.IntVar(value=5)
        self.var_k = tk.IntVar(value=5)
        self.var_muestras = tk.IntVar(value=400)
        self.var_ganadora = tk.StringVar(value="Clase ganadora: ---")

        self._construir_ui()

    def _construir_ui(self):
        panel = ttk.Frame(self.root, padding=10)
        panel.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Button(panel, text="Cargar imagen de prueba", command=self.elegir_imagen).pack(fill=tk.X)
        ttk.Label(panel, textvariable=self.var_ruta, wraplength=240, foreground="#555").pack(
            anchor="w", pady=(2, 10)
        )

        form = ttk.LabelFrame(panel, text="Parámetros de evaluación", padding=8)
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
            ("Vecinos K (K-NN)", ttk.Spinbox(form, from_=1, to=51, width=10, textvariable=self.var_k)),
            ("Ventanas a evaluar", ttk.Spinbox(form, from_=20, to=5000, increment=50, width=10, textvariable=self.var_muestras)),
        ]
        for i, (txt, widget) in enumerate(filas):
            ttk.Label(form, text=txt).grid(row=i, column=0, sticky="w", pady=3)
            widget.grid(row=i, column=1, sticky="e", padx=(8, 0), pady=3)

        ttk.Button(
            panel,
            text="Evaluar imagen completa (K-NN + Voz)",
            command=self.evaluar_imagen,
        ).pack(fill=tk.X, pady=10)

        ttk.Label(
            panel,
            textvariable=self.var_ganadora,
            font=("Segoe UI", 11, "bold"),
            foreground="#1b5e20",
        ).pack(anchor="w", pady=(0, 6))

        ttk.Label(panel, text="Resultados y Top 3 coincidencias").pack(anchor="w")
        caja = ttk.Frame(panel)
        caja.pack(fill=tk.BOTH, expand=True)
        self.salida = tk.Text(caja, width=42, height=22, state="disabled", font=("Consolas", 9))
        sb = ttk.Scrollbar(caja, command=self.salida.yview)
        self.salida.configure(yscrollcommand=sb.set)
        self.salida.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        derecha = ttk.Frame(self.root)
        derecha.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.fig = Figure(figsize=(9, 7.5))
        self.ax = self.fig.add_subplot(111)
        self.ax.axis("off")
        self.canvas = FigureCanvasTkAgg(self.fig, master=derecha)
        NavigationToolbar2Tk(self.canvas, derecha).update()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.estado = tk.StringVar(value="Carga una imagen de prueba para evaluar contra dataset/.")
        ttk.Label(self.root, textvariable=self.estado, relief="sunken", anchor="w").pack(
            side=tk.BOTTOM, fill=tk.X
        )

    def _escribir_salida(self, texto: str, limpiar: bool = False):
        self.salida.configure(state="normal")
        if limpiar:
            self.salida.delete("1.0", tk.END)
        self.salida.insert(tk.END, texto + "\n")
        self.salida.see(tk.END)
        self.salida.configure(state="disabled")

    def elegir_imagen(self):
        ruta = filedialog.askopenfilename(
            title="Selecciona una imagen de prueba",
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("Todos", "*.*")],
        )
        if not ruta:
            return
        datos = np.fromfile(ruta, dtype=np.uint8)
        img = cv2.imdecode(datos, cv2.IMREAD_COLOR)
        if img is None:
            messagebox.showerror("Error", f"No se pudo leer la imagen:\n{ruta}")
            return
        self.ruta_prueba = ruta
        self.imagen_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.var_ruta.set(os.path.basename(ruta))

        self.ax.clear()
        self.ax.imshow(self.imagen_rgb)
        self.ax.set_title(f"Imagen de prueba: {os.path.basename(ruta)}")
        self.ax.axis("off")
        self.fig.tight_layout()
        self.canvas.draw_idle()
        self.estado.set("Imagen cargada. Presiona 'Evaluar imagen completa'.")

    def _cargar_registros_entrenamiento(self, ventana: int) -> list[dict]:
        base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
        archivos = sorted(glob.glob(os.path.join(base_dir, "*", "*.txt")))
        registros = []
        for path in archivos:
            rec = cargar_dataset_txt(path)
            if len(rec["X"]) > 0:
                registros.append(rec)

        coincidentes = [r for r in registros if r["ventana"] == f"{ventana}x{ventana}"]
        return coincidentes if coincidentes else registros

    def evaluar_imagen(self):
        if self.imagen_rgb is None:
            messagebox.showwarning("Aviso", "Primero carga una imagen de prueba.")
            return

        w = int(self.var_ventana.get())
        k = int(self.var_k.get())
        n_muestras = int(self.var_muestras.get())

        registros = self._cargar_registros_entrenamiento(w)
        if not registros:
            messagebox.showerror(
                "Sin datos de entrenamiento",
                "No se encontraron archivos .txt en la carpeta dataset/<Contexto>/.",
            )
            return

        try:
            X_test, xs_test, ys_test = extraer_ventanas_rgb(
                self.imagen_rgb,
                tam_ventana=w,
                max_muestras=n_muestras,
            )
        except ValueError as exc:
            messagebox.showerror("Error", str(exc))
            return

        X_train = np.vstack([r["X"] for r in registros])
        y_contexto = []
        for r in registros:
            y_contexto.extend([r["contexto"]] * len(r["X"]))

        predicciones = knn_clasificar_desde_cero(X_train, y_contexto, X_test, k=k)
        total = float(len(predicciones))

        contextos = sorted({r["contexto"] for r in registros})
        porcentajes_ctx = {
            ctx: (sum(1 for p in predicciones if p == ctx) / total) * 100.0
            for ctx in contextos
        }

        # Calcular coincidencia de la imagen de prueba contra cada archivo/imagen de entrenamiento
        ranking_archivos: list[tuple[float, dict]] = []
        for r in registros:
            dists = np.linalg.norm(X_test[:, np.newaxis, :] - r["X"][np.newaxis, :, :], axis=2)
            min_dists = np.min(dists, axis=1)
            cercanas = float(np.mean(min_dists <= 35.0)) * 100.0
            dist_media = float(np.mean(min_dists))
            puntaje = cercanas if cercanas > 0.0 else 100.0 / (1.0 + dist_media / 25.0)
            ranking_archivos.append((puntaje, r))

        ranking_archivos.sort(key=lambda item: item[0], reverse=True)
        ganadora_ctx = max(porcentajes_ctx.items(), key=lambda kv: kv[1])[0]

        lineas = [
            f"Imagen: {os.path.basename(self.ruta_prueba or '')}",
            f"Ventana: {w}x{w} | K={k} | Muestras={len(X_test)}",
            "",
            "--- COINCIDENCIA POR CONTEXTO ---",
        ]
        for ctx, pct in sorted(porcentajes_ctx.items(), key=lambda kv: kv[1], reverse=True):
            lineas.append(f"  {ctx}: {pct:.2f}%")

        lineas.append("")
        lineas.append("--- TOP 3 IMÁGENES DE ENTRENAMIENTO ---")
        for idx, (score, rec) in enumerate(ranking_archivos[:3], start=1):
            lineas.append(
                f"  {idx}. {rec['imagen']} [{rec['contexto']}] -> {score:.2f}%"
            )

        lineas.append("")
        lineas.append(f"CLASE GANADORA: {ganadora_ctx}")
        texto_reporte = "\n".join(lineas)

        print("\n" + texto_reporte)
        self._escribir_salida(texto_reporte, limpiar=True)
        self.var_ganadora.set(f"Clase ganadora: {ganadora_ctx}")
        self.estado.set(f"Evaluación completada. Clase ganadora: {ganadora_ctx}")

        # Visualizar puntos evaluados sobre la imagen
        self.ax.clear()
        self.ax.imshow(self.imagen_rgb)
        self.ax.scatter(
            xs_test,
            ys_test,
            s=max(12.0, float(w * w) * 0.8),
            c="cyan",
            alpha=0.55,
            edgecolors="black",
            linewidths=0.4,
        )
        self.ax.set_title(f"Evaluación completa ({w}x{w}) -> {ganadora_ctx}")
        self.ax.axis("off")
        self.fig.tight_layout()
        self.canvas.draw_idle()

        hablar_clase_ganadora(ganadora_ctx)


if __name__ == "__main__":
    root = tk.Tk()
    Fase2KnnApp(root)
    root.mainloop()