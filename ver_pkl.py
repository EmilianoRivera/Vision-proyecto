from pathlib import Path
import pickle
import numpy as np

ruta = Path("biomas_registrados.pkl")

if not ruta.exists():
  print(f"No se encontró el archivo: {ruta.resolve()}")
else:
  with ruta.open("rb") as f:
    datos = pickle.load(f)

  print(f"Archivo: {ruta.resolve()}")
  print(f"Biomas registrados ({len(datos)}): {list(datos.keys())}\n")

  for bioma, etiquetas in datos.items():
    print(f"=== Bioma: {bioma} ===")
    for etiqueta, info in etiquetas.items():
      pixeles = info.get("pixeles", []) if isinstance(info, dict) else []
      n_pix = len(pixeles)
      if n_pix > 0:
        arr = np.array(pixeles, dtype=np.float32)
        h_m, s_m, v_m = arr.mean(axis=0)
        muestra = pixeles[:3]
        print(
            f"  - {etiqueta}: {n_pix} píxeles | "
            f"HSV promedio=({h_m:.1f}, {s_m:.1f}, {v_m:.1f}) | "
            f"muestra={muestra}"
        )
      else:
        print(f"  - {etiqueta}: 0 píxeles")
    print()