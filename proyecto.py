from pathlib import Path
import pickle
import threading
import cv2
import numpy as np

BIOMAS_CONOCIDOS = ["playas", "montañas", "laguna", "praderas", "bosque"]


def leer_archivos(carpeta_ruta: str = "../VOGEL"):
  """
    Lee imágenes (incluyendo subcarpetas si existen) y detecta un bioma
    sugerido según la carpeta padre o el nombre del archivo.
    """
  carpeta = Path(carpeta_ruta)
  extensiones = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
  imagenes = []

  if not carpeta.exists():
    print(f"La carpeta no existe: {carpeta.resolve()}")
    return imagenes

  for archivo in sorted(carpeta.rglob("*")):
    if archivo.is_file() and archivo.suffix.lower() in extensiones:
      img_bgr = cv2.imread(str(archivo), cv2.IMREAD_COLOR)
      if img_bgr is None:
        print(f"Advertencia: no se pudo leer {archivo.name}, se omite.")
        continue

      img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

      # Intenta detectar el bioma desde la carpeta contenedora o el nombre
      texto_busqueda = f"{archivo.parent.name.lower()} {archivo.stem.lower()}"
      bioma_detectado = ""
      for b in BIOMAS_CONOCIDOS:
        if b in texto_busqueda or b.rstrip("s") in texto_busqueda:
          bioma_detectado = b
          break

      imagenes.append({
          "nombre": archivo.name,
          "stem": archivo.stem,
          "ruta": archivo,
          "bioma_sugerido": bioma_detectado,
          "bgr": img_bgr,
          "hsv": img_hsv,
      })

  return imagenes


def pedir_puntos_aleatorios(
    imagen_hsv: np.ndarray, margen: int = 0, seed: int | None = None
) -> list[tuple[int, int]]:
  alto, ancho = imagen_hsv.shape[:2]
  if alto <= 2 * margen or ancho <= 2 * margen:
    raise ValueError(
        "El margen es demasiado grande para el tamaño de la imagen."
    )

  while True:
    try:
      n_puntos = int(
          input("Ingresa el número de puntos aleatorios a generar: ")
      )
      if n_puntos <= 0:
        print("Ingresa un número entero mayor que 0.")
        continue
      break
    except ValueError:
      print("Entrada inválida. Escribe un número entero.")

  rng = np.random.default_rng(seed)
  xs = rng.integers(margen, ancho - margen, size=n_puntos)
  ys = rng.integers(margen, alto - margen, size=n_puntos)

  return [(int(x), int(y)) for x, y in zip(xs, ys)]


def pedir_tamano_ventana(imagen_hsv: np.ndarray) -> int:
  alto, ancho = imagen_hsv.shape[:2]
  while True:
    try:
      tam_ventana = int(
          input("Ingresa el tamaño de la ventana (impar, ej. 1, 3, 5, 7, 9): ")
      )
      if tam_ventana <= 0 or tam_ventana % 2 == 0:
        print("Ingresa un número entero positivo e IMPAR.")
        continue
      if tam_ventana >= alto or tam_ventana >= ancho:
        print(
            "El tamaño de ventana es mayor o igual que el tamaño de la imagen."
        )
        continue
      return tam_ventana
    except ValueError:
      print("Entrada inválida. Escribe un número entero impar.")


def dibujar_puntos_en_imagen(
    imagen_base: np.ndarray,
    puntos: list[tuple[int, int]],
    color_bgr: tuple[int, int, int] = (0, 0, 255),
    radio: int = 3,
    grosor: int = -1,
    mostrar: bool = False,
    titulo_ventana: str = "Puntos aleatorios",
) -> np.ndarray:
  img_dibujada = imagen_base.copy()
  for x, y in puntos:
    cv2.circle(img_dibujada, (x, y), radio, color_bgr, grosor)

  if mostrar:
    cv2.imshow(titulo_ventana, img_dibujada)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

  return img_dibujada


def extraer_y_dibujar_ventanas(
    imagen_base: np.ndarray,
    imagen_hsv: np.ndarray,
    puntos: list[tuple[int, int]],
    tam_ventana: int | None = None,
    color_rect_bgr: tuple[int, int, int] = (0, 255, 0),
    grosor_rect: int = 1,
    mostrar: bool = True,
    titulo_ventana: str = "Ventanas",
) -> tuple[np.ndarray, list[np.ndarray], int]:
  """
    PASO A PASO DE CÓMO SE CONSTRUYE LA VENTANA (EJ. 5x5):

    1) Radio entero: radio = tam_ventana // 2
       (x-r, y-r) ............. (x+r, y-r)
           .        (x,y)        .
       (x-r, y+r) ............. (x+r, y+r)

    2) Bordes seguros con max(0, ...) y min(limite, ...):
       x0 = max(0, x - radio), x1 = min(ancho, x + radio + 1)
       y0 = max(0, y - radio), y1 = min(alto, y + radio + 1)

    3) Recorte en NumPy [y0:y1, x0:x1] y rectángulo en BGR.
    """
  if tam_ventana is None:
    tam_ventana = pedir_tamano_ventana(imagen_hsv)

  alto, ancho = imagen_hsv.shape[:2]
  radio = tam_ventana // 2
  img_dibujada = imagen_base.copy()
  ventanas_hsv = []

  for x, y in puntos:
    x0 = max(0, x - radio)
    x1 = min(ancho, x + radio + 1)
    y0 = max(0, y - radio)
    y1 = min(alto, y + radio + 1)

    ventanas_hsv.append(imagen_hsv[y0:y1, x0:x1])

    if tam_ventana == 1:
      cv2.circle(img_dibujada, (x, y), 1, color_rect_bgr, -1)
    else:
      cv2.rectangle(
          img_dibujada,
          (x0, y0),
          (max(x0, x1 - 1), max(y0, y1 - 1)),
          color_rect_bgr,
          grosor_rect,
      )

  if mostrar:
    cv2.imshow(titulo_ventana, img_dibujada)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

  return img_dibujada, ventanas_hsv, tam_ventana


def distancia_hsv_cilindrica(hsv1, hsv2):
  h1 = float(hsv1[0]) * (2 * np.pi / 180.0)
  s1 = float(hsv1[1]) / 255.0
  v1 = float(hsv1[2]) / 255.0

  h2 = float(hsv2[0]) * (2 * np.pi / 180.0)
  s2 = float(hsv2[1]) / 255.0
  v2 = float(hsv2[2]) / 255.0

  x1, y1, z1 = s1 * np.cos(h1), s1 * np.sin(h1), v1
  x2, y2, z2 = s2 * np.cos(h2), s2 * np.sin(h2), v2

  distancia = float(np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2))
  similitud = float(1.0 - (distancia / np.sqrt(5.0)))
  return distancia, similitud


def color_grupo_bgr(grupo_id: int) -> tuple[int, int, int]:
  rng = np.random.default_rng(grupo_id * 97 + 13)
  return tuple(int(c) for c in rng.integers(40, 255, size=3))


def dibujar_estado_grupos(
    imagen_base: np.ndarray,
    puntos: list[tuple[int, int]],
    asignacion_grupo: list[int],
    tam_ventana: int,
    iteracion: int,
) -> np.ndarray:
  lienzo = imagen_base.copy()
  radio = tam_ventana // 2

  for (x, y), gid in zip(puntos, asignacion_grupo):
    color = color_grupo_bgr(gid)
    x0 = max(0, x - radio)
    x1 = min(lienzo.shape[1], x + radio + 1)
    y0 = max(0, y - radio)
    y1 = min(lienzo.shape[0], y + radio + 1)

    if tam_ventana == 1:
      cv2.circle(lienzo, (x, y), 3, color, -1)
    else:
      cv2.rectangle(
          lienzo,
          (x0, y0),
          (max(x0, x1 - 1), max(y0, y1 - 1)),
          color,
          2,
      )
      cv2.circle(lienzo, (x, y), 2, color, -1)

    cv2.putText(
        lienzo,
        f"G{gid}",
        (x0, max(12, y0 - 3)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        color,
        1,
        cv2.LINE_AA,
    )

  cv2.putText(
      lienzo,
      f"Iteracion {iteracion} | Grupos activos: {len(set(asignacion_grupo))}",
      (10, 22),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.6,
      (255, 255, 255),
      2,
      cv2.LINE_AA,
  )
  return lienzo


def _compactar_grupos(grupos: list[int]) -> list[int]:
  mapa = {}
  nuevo_id = 0
  compactos = []
  for g in grupos:
    if g not in mapa:
      mapa[g] = nuevo_id
      nuevo_id += 1
    compactos.append(mapa[g])
  return compactos


def _calcular_centroides(
    hsv_ventanas: list[np.ndarray], grupos: list[int]
) -> dict[int, np.ndarray]:
  acumulados: dict[int, list[np.ndarray]] = {}
  for vec, gid in zip(hsv_ventanas, grupos):
    acumulados.setdefault(gid, []).append(vec)
  return {
      gid: np.mean(np.array(vecs, dtype=np.float32), axis=0)
      for gid, vecs in acumulados.items()
  }


def fusionar_ventanas_hsv(
    imagen_base: np.ndarray,
    puntos: list[tuple[int, int]],
    ventanas_hsv: list[np.ndarray],
    tam_ventana: int,
    umbral_similitud: float = 0.85,
    max_iteraciones: int = 15,
    mostrar_cada_iteracion: bool = True,
):
  n = len(ventanas_hsv)
  if n == 0:
    return [], []

  hsv_ventanas = [
      v.reshape(-1, 3).mean(axis=0).astype(np.float32) for v in ventanas_hsv
  ]
  grupos = list(range(n))

  if mostrar_cada_iteracion:
    img_init = dibujar_estado_grupos(
        imagen_base, puntos, grupos, tam_ventana, iteracion=0
    )
    cv2.imshow("Fusion HSV - Iteracion 0", img_init)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

  for it in range(1, max_iteraciones + 1):
    grupos = _compactar_grupos(grupos)
    centroides = _calcular_centroides(hsv_ventanas, grupos)
    ids_activos = sorted(centroides.keys())

    if len(ids_activos) <= 1:
      break

    pares_candidatos = []
    for idx_a in range(len(ids_activos)):
      for idx_b in range(idx_a + 1, len(ids_activos)):
        ga = ids_activos[idx_a]
        gb = ids_activos[idx_b]
        _, sim = distancia_hsv_cilindrica(centroides[ga], centroides[gb])
        if sim >= umbral_similitud:
          pares_candidatos.append((sim, ga, gb))

    pares_candidatos.sort(key=lambda item: item[0], reverse=True)
    grupos_ya_absorbidos = set()
    fusiones_en_iter = 0

    for sim, ga, gb in pares_candidatos:
      if ga in grupos_ya_absorbidos or gb in grupos_ya_absorbidos:
        continue
      for idx in range(n):
        if grupos[idx] == gb:
          grupos[idx] = ga
      grupos_ya_absorbidos.add(gb)
      fusiones_en_iter += 1

    grupos = _compactar_grupos(grupos)

    if mostrar_cada_iteracion:
      img_it = dibujar_estado_grupos(
          imagen_base, puntos, grupos, tam_ventana, iteracion=it
      )
      cv2.imshow(f"Fusion HSV - Iteracion {it}", img_it)
      cv2.waitKey(0)
      cv2.destroyAllWindows()

    if fusiones_en_iter == 0:
      break

  return grupos, hsv_ventanas


def _hsv_promedio_lista_pixeles(
    pixeles: list[tuple[int, int, int]], max_muestras: int = 2000
) -> np.ndarray | None:
  if not pixeles:
    return None
  arr = np.array(pixeles, dtype=np.float32)
  if len(arr) > max_muestras:
    rng = np.random.default_rng(0)
    idx = rng.choice(len(arr), size=max_muestras, replace=False)
    arr = arr[idx]
  return arr.mean(axis=0)


def sugerir_etiqueta_hsv(
    hsv_grupo: np.ndarray,
    biomas_registrados: dict,
    nombre_bioma: str,
) -> tuple[str | None, float]:
  """
    Busca la etiqueta ya registrada más parecida en HSV (priorizando el bioma
    actual) para sugerirla rápido al etiquetar muchas imágenes.
    """
  candidatos: list[tuple[str, np.ndarray, int]] = []

  # Prioridad 1: etiquetas del mismo bioma
  etiquetas_mismo_bioma = biomas_registrados.get(nombre_bioma, {})
  for etq, info in etiquetas_mismo_bioma.items():
    ref = _hsv_promedio_lista_pixeles(
        info.get("pixeles", []) if isinstance(info, dict) else []
    )
    if ref is not None:
      candidatos.append((etq, ref, 0))

  # Prioridad 2: etiquetas de otros biomas como respaldo
  for b_name, etq_dict in biomas_registrados.items():
    if b_name == nombre_bioma:
      continue
    for etq, info in etq_dict.items():
      ref = _hsv_promedio_lista_pixeles(
          info.get("pixeles", []) if isinstance(info, dict) else []
      )
      if ref is not None:
        candidatos.append((etq, ref, 1))

  if not candidatos:
    return None, 0.0

  mejor_etq = None
  mejor_score = -1.0
  for etq, ref, prioridad in candidatos:
    _, sim = distancia_hsv_cilindrica(hsv_grupo, ref)
    # Pequeña bonificación a etiquetas del mismo bioma
    score = sim + (0.03 if prioridad == 0 else 0.0)
    if score > mejor_score:
      mejor_score = score
      mejor_etq = etq

  return mejor_etq, min(1.0, mejor_score)


def etiquetar_grupos_con_imagen_visible(
    imagen_final_grupos: np.ndarray,
    ventanas_hsv: list[np.ndarray],
    grupos: list[int],
    biomas_registrados: dict,
    bioma_sugerido: str = "",
    titulo_ventana: str = "Grupos finales (mantén visible para etiquetar)",
) -> tuple[str | None, dict[int, str]]:
  """
    Muestra la imagen con los grupos finales en pantalla mientras permite
    escribir el bioma y las etiquetas por consola sin que se cierre la ventana.
    """
  acum: dict[int, list[np.ndarray]] = {}
  for ventana, gid in zip(ventanas_hsv, grupos):
    acum.setdefault(gid, []).append(ventana.reshape(-1, 3).astype(np.float32))

  resumen_hsv = {
      gid: np.vstack(vecs).mean(axis=0) for gid, vecs in acum.items()
  }

  resultado: dict[str, object] = {"bioma": None, "etiquetas": {}, "listo": False}

  def _preguntar_en_consola():
    print("\n--- Resumen de grupos encontrados ---")
    for gid in sorted(resumen_hsv.keys()):
      h_m, s_m, v_m = resumen_hsv[gid]
      print(
          f"  G{gid} | Ventanas: {len(acum[gid])} | "
          f"HSV promedio: ({h_m:.1f}, {s_m:.1f}, {v_m:.1f})"
      )

    prompt_bioma = (
        f"Bioma para esta imagen [{bioma_sugerido}] (Enter=aceptar, "
        f"'omitir'=saltar imagen, o escribe otro bioma): "
        if bioma_sugerido
        else "Bioma para esta imagen (playas, montañas, laguna, praderas, bosque o 'omitir'): "
    )
    bioma_ingresado = input(prompt_bioma).strip()
    if not bioma_ingresado:
      bioma_ingresado = bioma_sugerido or "sin_bioma"

    if bioma_ingresado.lower() in {"omitir", "skip", "s"}:
      resultado["bioma"] = None
      resultado["listo"] = True
      return

    etiquetas_g: dict[int, str] = {}
    for gid in sorted(resumen_hsv.keys()):
      sugerida, sim_sug = sugerir_etiqueta_hsv(
          resumen_hsv[gid], biomas_registrados, bioma_ingresado
      )
      if sugerida:
        etq = input(
            f"  Etiqueta para G{gid} [sugerida: '{sugerida}' sim={sim_sug:.2f}] "
            f"(Enter=aceptar, o escribe etiqueta): "
        ).strip()
        etiquetas_g[gid] = etq if etq else sugerida
      else:
        etq = input(
            f"  Etiqueta para G{gid} (Enter para 'grupo_{gid}'): "
        ).strip()
        etiquetas_g[gid] = etq if etq else f"grupo_{gid}"

    resultado["bioma"] = bioma_ingresado
    resultado["etiquetas"] = etiquetas_g
    resultado["listo"] = True

  hilo_input = threading.Thread(target=_preguntar_en_consola, daemon=True)
  hilo_input.start()

  cv2.imshow(titulo_ventana, imagen_final_grupos)
  while not resultado["listo"]:
    cv2.waitKey(30)
  cv2.destroyAllWindows()

  return resultado["bioma"], resultado["etiquetas"]  # type: ignore


def construir_estructura_bioma(
    nombre_bioma: str,
    ventanas_hsv: list[np.ndarray],
    grupos: list[int],
    etiquetas_por_grupo: dict[int, str],
    base_biomas: dict | None = None,
) -> dict:
  if base_biomas is None:
    base_biomas = {}

  bioma_dict = base_biomas.setdefault(nombre_bioma, {})

  for ventana, gid in zip(ventanas_hsv, grupos):
    etiqueta = etiquetas_por_grupo.get(gid, f"grupo_{gid}")
    entrada_etiqueta = bioma_dict.setdefault(etiqueta, {"pixeles": []})

    pixeles_ventana = ventana.reshape(-1, 3)
    for h, s, v in pixeles_ventana:
      entrada_etiqueta["pixeles"].append((int(h), int(s), int(v)))

  return base_biomas


def guardar_biomas(
    biomas: dict, ruta_archivo: str = "biomas_registrados.pkl"
) -> Path:
  ruta = Path(ruta_archivo)
  with ruta.open("wb") as f:
    pickle.dump(biomas, f, protocol=pickle.HIGHEST_PROTOCOL)
  print(f"Biomas guardados en: {ruta.resolve()}")
  return ruta


def cargar_biomas(ruta_archivo: str = "biomas_registrados.pkl") -> dict:
  ruta = Path(ruta_archivo)
  if not ruta.exists():
    print(f"No existe el archivo {ruta.resolve()}, se inicia diccionario vacío.")
    return {}
  with ruta.open("rb") as f:
    return pickle.load(f)


def grupos_query_a_descriptores(
    ventanas_hsv_query: list[np.ndarray], grupos_query: list[int]
) -> list[dict]:
  acum: dict[int, list[np.ndarray]] = {}
  for ventana, gid in zip(ventanas_hsv_query, grupos_query):
    acum.setdefault(gid, []).append(ventana.reshape(-1, 3).astype(np.float32))

  total_ventanas = max(1, len(ventanas_hsv_query))
  descriptores = []
  for gid in sorted(acum.keys()):
    todos_pix = np.vstack(acum[gid])
    descriptores.append({
        "grupo_id": gid,
        "num_ventanas": len(acum[gid]),
        "peso": len(acum[gid]) / total_ventanas,
        "hsv_promedio": todos_pix.mean(axis=0),
    })
  return descriptores


def clasificar_query_por_bioma(
    biomas: dict,
    ventanas_hsv_query: list[np.ndarray],
    grupos_query: list[int],
) -> tuple[str | None, list[tuple[str, float]]]:
  if not biomas or not ventanas_hsv_query or not grupos_query:
    return None, []

  desc_query = grupos_query_a_descriptores(ventanas_hsv_query, grupos_query)
  ranking: list[tuple[str, float]] = []

  for nombre_bioma, etiquetas_dict in biomas.items():
    refs_bioma = []
    for etiqueta, info in etiquetas_dict.items():
      pixeles = info.get("pixeles", []) if isinstance(info, dict) else []
      hsv_ref = _hsv_promedio_lista_pixeles(pixeles)
      if hsv_ref is not None:
        refs_bioma.append((etiqueta, hsv_ref))

    if not refs_bioma:
      continue

    puntaje_bioma = 0.0
    for gq in desc_query:
      mejor_sim_grupo = max(
          distancia_hsv_cilindrica(gq["hsv_promedio"], hsv_ref)[1]
          for _, hsv_ref in refs_bioma
      )
      puntaje_bioma += gq["peso"] * mejor_sim_grupo

    ranking.append((nombre_bioma, float(puntaje_bioma)))

  ranking.sort(key=lambda par: par[1], reverse=True)
  mejor_bioma = ranking[0][0] if ranking else None
  return mejor_bioma, ranking


def decir_bioma_en_bocina(texto: str) -> None:
  print(f"[VOZ / BOCINA]: {texto}")
  try:
    import pyttsx3  # type: ignore

    motor = pyttsx3.init()
    motor.say(texto)
    motor.runAndWait()
  except Exception as exc:
    print(f"(Aviso: no se pudo reproducir por bocina: {exc})")


if __name__ == "__main__":
  ARCHIVO_BIOMAS = "biomas_registrados.pkl"
  biomas_registrados = cargar_biomas(ARCHIVO_BIOMAS)

  ruta_carpeta = input(
      "Ingresa la ruta de la carpeta de imágenes (Enter para ../VOGEL): "
  ).strip()
  if not ruta_carpeta:
    ruta_carpeta = "../VOGEL"

  imagenes = leer_archivos(ruta_carpeta)
  if not imagenes:
    print("No se encontraron imágenes válidas para procesar.")
  else:
    print(f"Se encontraron {len(imagenes)} imágenes.")
    # Pedimos puntos y tamaño de ventana una vez para el lote (puedes cambiar si deseas)
    puntos = pedir_puntos_aleatorios(imagenes[0]["hsv"], margen=4, seed=42)
    tam_ventana = pedir_tamano_ventana(imagenes[0]["hsv"])
    mostrar_pasos = (
        input("¿Mostrar ventanas intermedias/iteraciones? (s/N): ")
        .strip()
        .lower()
        == "s"
    )

    max_imgs_texto = input(
        f"¿Cuántas imágenes procesar en esta sesión? (Enter para todas las {len(imagenes)}): "
    ).strip()
    limite_imgs = int(max_imgs_texto) if max_imgs_texto.isdigit() else len(imagenes)

    for idx, item in enumerate(imagenes[:limite_imgs], start=1):
      img_hsv = item["hsv"]
      img_bgr = item["bgr"]

      # Si la imagen tiene distinto tamaño, ajustamos puntos seguros dentro de sus límites
      alto, ancho = img_hsv.shape[:2]
      radio = tam_ventana // 2
      puntos_img = [
          (min(max(radio, x), ancho - radio - 1), min(max(radio, y), alto - radio - 1))
          for x, y in puntos
      ]

      print(f"\n=== [{idx}/{limite_imgs}] {item['nombre']} ===")
      _, ventanas_hsv, _ = extraer_y_dibujar_ventanas(
          img_bgr,
          img_hsv,
          puntos_img,
          tam_ventana=tam_ventana,
          mostrar=mostrar_pasos,
      )

      grupos, _ = fusionar_ventanas_hsv(
          imagen_base=img_bgr,
          puntos=puntos_img,
          ventanas_hsv=ventanas_hsv,
          tam_ventana=tam_ventana,
          umbral_similitud=0.85,
          max_iteraciones=15,
          mostrar_cada_iteracion=mostrar_pasos,
      )

      img_grupos_final = dibujar_estado_grupos(
          img_bgr,
          puntos_img,
          grupos,
          tam_ventana,
          iteracion=99,
      )

      bioma_elegido, etiquetas_g = etiquetar_grupos_con_imagen_visible(
          imagen_final_grupos=img_grupos_final,
          ventanas_hsv=ventanas_hsv,
          grupos=grupos,
          biomas_registrados=biomas_registrados,
          bioma_sugerido=item["bioma_sugerido"],
          titulo_ventana=f"Grupos finales - {item['nombre']}",
      )

      if bioma_elegido is None:
        print(f"Imagen {item['nombre']} omitida.")
        continue

      construir_estructura_bioma(
          nombre_bioma=bioma_elegido,
          ventanas_hsv=ventanas_hsv,
          grupos=grupos,
          etiquetas_por_grupo=etiquetas_g,
          base_biomas=biomas_registrados,
      )

      # Guardamos cada 5 imágenes para no perder progreso en un dataset grande
      if idx % 5 == 0 or idx == limite_imgs:
        guardar_biomas(biomas_registrados, ARCHIVO_BIOMAS)

    biomas_guardados = cargar_biomas(ARCHIVO_BIOMAS)
    if not biomas_guardados:
        print(
            "\nNo hay biomas registrados aún en"
            f" '{ARCHIVO_BIOMAS}'. Registra al menos uno antes de probar queries."
        )
    else:
        print("\n=== Modo clasificación de imágenes query ===")
        # Reutilizamos tam_ventana y puntos si ya existen en la sesión;
        # si ejecutas este bloque por separado, te pedirá tam_ventana y n_puntos.
        if "tam_ventana" not in locals():
            tam_ventana = int(
                input(
                    "Tamaño de ventana impar para queries (ej. 1, 3, 5, 7, 9): "
                ).strip()
                or "5"
            )
    if "puntos" not in locals():
      n_pts_q = int(
          input("Número de puntos aleatorios por query (ej. 300): ").strip()
          or "300"
      )
      rng_q = np.random.default_rng(100)
      puntos_base_q = None
    else:
      n_pts_q = len(puntos)
      rng_q = np.random.default_rng(100)
      puntos_base_q = puntos

    mostrar_grupos_q = (
        input("¿Mostrar imagen con grupos de cada query? (s/N): ")
        .strip()
        .lower()
        == "s"
    )

    while True:
      entrada_q = input(
          "\nRuta de imagen query o carpeta de queries (Enter para salir): "
      ).strip()
      if not entrada_q:
        print("Saliendo del modo de consultas.")
        break

      ruta_q = Path(entrada_q)
      if not ruta_q.exists():
        print(f"No se encontró la ruta: {ruta_q}")
        continue

      # Soporta tanto una sola imagen como una carpeta con varias queries
      if ruta_q.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
        archivos_q = [
            p for p in sorted(ruta_q.rglob("*")) if p.is_file() and p.suffix.lower() in exts
        ]
        if not archivos_q:
          print("No se encontraron imágenes válidas en esa carpeta.")
          continue
      else:
        archivos_q = [ruta_q]

      for arq_q in archivos_q:
        q_bgr = cv2.imread(str(arq_q), cv2.IMREAD_COLOR)
        if q_bgr is None:
          print(f"Advertencia: no se pudo leer {arq_q.name}, se omite.")
          continue

        q_hsv = cv2.cvtColor(q_bgr, cv2.COLOR_BGR2HSV)
        alto_q, ancho_q = q_hsv.shape[:2]
        radio_q = tam_ventana // 2

        if alto_q <= tam_ventana or ancho_q <= tam_ventana:
          print(
              f"Advertencia: {arq_q.name} es muy pequeña para ventana"
              f" {tam_ventana}x{tam_ventana}, se omite."
          )
          continue

        if puntos_base_q is not None:
          pts_q = [
              (
                  min(max(radio_q, x), ancho_q - radio_q - 1),
                  min(max(radio_q, y), alto_q - radio_q - 1),
              )
              for x, y in puntos_base_q
          ]
        else:
          xs_q = rng_q.integers(radio_q, ancho_q - radio_q, size=n_pts_q)
          ys_q = rng_q.integers(radio_q, alto_q - radio_q, size=n_pts_q)
          pts_q = [(int(x), int(y)) for x, y in zip(xs_q, ys_q)]

        _, ventanas_q_hsv, _ = extraer_y_dibujar_ventanas(
            q_bgr,
            q_hsv,
            pts_q,
            tam_ventana=tam_ventana,
            mostrar=False,
        )

        grupos_q, _ = fusionar_ventanas_hsv(
            imagen_base=q_bgr,
            puntos=pts_q,
            ventanas_hsv=ventanas_q_hsv,
            tam_ventana=tam_ventana,
            umbral_similitud=0.85,
            max_iteraciones=15,
            mostrar_cada_iteracion=False,
        )

        mejor_bioma, ranking = clasificar_query_por_bioma(
            biomas_guardados, ventanas_q_hsv, grupos_q
        )

        print(f"\nQuery: {arq_q.name}")
        for nombre_b, puntaje in ranking:
          print(f"  - {nombre_b}: {puntaje:.4f}")

        if mejor_bioma:
          decir_bioma_en_bocina(f"El bioma más parecido es {mejor_bioma}")
        else:
          print("No se pudo determinar un bioma.")

        if mostrar_grupos_q:
          img_q_grupos = dibujar_estado_grupos(
              q_bgr, pts_q, grupos_q, tam_ventana, iteracion=99
          )
          cv2.imshow(f"Grupos query - {arq_q.name}", img_q_grupos)
          cv2.waitKey(0)
          cv2.destroyAllWindows()