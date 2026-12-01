"""
Preprocesamiento de imagenes de ojos de Rohu (Labeo rohita).

Misma homologacion al formato DNC que preprocess_ojos_trucha.py:
  - Detecta el OJO con el detector FRST de 3 etapas (ver preprocess_ojos_trucha)
  - Recorta un cuadrado centrado en el ojo, con contexto de cabeza/piel
    alrededor (calibrado visualmente contra Mendeley/DNC, EYE_PAD=2.5)
  - Normaliza contraste (CLAHE) y baja la calidad (blur leve + JPEG 82)
  - Redimensiona a TARGET_SIZE x TARGET_SIZE

El detector se importa de preprocess_ojos_trucha para no duplicar el algoritmo;
Rohu es un caso mas facil que trucha (cabeza siempre horizontal, fondo limpio,
sin la piel mojada llena de brillos especulares).

Estructura:
  Rohu/Training/Fresh_Eyes/    -> rohu_ojos_procesados/Training/Fresh_Eyes/
  Rohu/Training/Nonfresh_Eyes/ -> rohu_ojos_procesados/Training/Nonfresh_Eyes/
  Rohu/Testing/Fresh_Eyes/     -> rohu_ojos_procesados/Testing/Fresh_Eyes/
  Rohu/Testing/Nonfresh_Eyes/  -> rohu_ojos_procesados/Testing/Nonfresh_Eyes/

A diferencia de trucha, la etiqueta viene directo del nombre de la carpeta
(Fresh / Nonfresh), no de un mapeo dia -> frescura.

Uso:
    python preprocess_ojos_rohu.py            # procesa todo
    python preprocess_ojos_rohu.py --preview  # + grid de detecciones
    python preprocess_ojos_rohu.py --single X # debug de una imagen
"""

import argparse
import csv
import multiprocessing as mp
import os
import time

import cv2
from PIL import Image, ImageDraw

import preprocess_ojos_trucha as _T
from preprocess_ojos_trucha import detect_eye, crop_eye, TARGET_SIZE

# --- Ajuste de escala especifico de Rohu -----------------------------------
# En Rohu el ojo es grande y de tamano relativo consistente (la cabeza llena el
# encuadre). Con el rango de radios de trucha el detector prefiere manchitas
# oscuras pequenas de las escamas antes que el ojo: los circulos detectados
# salian diminutos y descentrados. Restringiendo el radio del iris a la banda
# donde realmente vive el ojo de Rohu se corrigieron 5 de 8 fallos auditados.
# Se aplica a nivel de modulo para que tambien lo hereden los workers de
# multiprocessing (que reimportan este archivo al arrancar).
_T.R_LIST = list(range(15, 30))
_T.FRST_RADII = [6, 7, 8, 9, 10, 12, 14, 16]
_T._MC.clear()

ROHU_DIR = "Rohu"
OUT_DIR = "rohu_ojos_procesados"

# IMPORTANTE: el score del ranker fue calibrado con trucha y NO transfiere a Rohu.
# Medido sobre 24 imagenes con overlay: 22/24 detecciones caen sobre el ojo (92%),
# pero los aciertos tienen scores de -2.2 a 7.0 -- el umbral de trucha (0.5)
# descartaria la mayoria de detecciones VALIDAS. Se usa un filtro permisivo:
# solo los 2 fallos observados tenian score <= -2.3, asi que -2.5 apenas recorta.
# El score se guarda igual en el CSV por si se quiere filtrar mas agresivamente.
ROHU_MIN_SCORE = -2.5

# EYE_PAD propio de Rohu: con el EYE_PAD=2.5 de Trucha/Mendeley el recorte
# queda demasiado abierto (se ve casi toda la cabeza, el ojo chico) porque en
# las fotos originales de Rohu el radio del ojo es chico relativo a la
# distancia ojo-borde de cabeza (fotos de cabeza completa, no de acercamiento
# al ojo como en Trucha). Calibrado visualmente contra Mendeley/Trucha:
# pad=1.5 da un encuadre comparable (ojo llenando la mayor parte del cuadro).
ROHU_EYE_PAD = 1.5

SPLITS = ["Training", "Testing"]
SUBSETS = ["Fresh_Eyes", "Nonfresh_Eyes"]

# etiqueta binaria: 0 = fresco, 1 = no_fresco (igual que FRESHNESS_CLASSES_2)
SUBSET_LABEL = {"Fresh_Eyes": 0, "Nonfresh_Eyes": 1}

EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def _process_one(args):
    src_path, out_path = args
    img = cv2.imread(src_path)
    if img is None:
        return "error", 0.0, None

    det = detect_eye(img)
    if det is None:
        return "error", 0.0, None

    cx, cy, r, score = det
    crop = crop_eye(img, cx, cy, r, pad=ROHU_EYE_PAD)
    if crop is None:
        return "error", 0.0, None

    cv2.imwrite(out_path, crop, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return ("ok" if score >= ROHU_MIN_SCORE else "dudosa"), float(score), crop


def process_all(preview=False, workers=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    if workers is None:
        workers = max(1, mp.cpu_count() - 1)

    rows = []
    preview_imgs = []
    total_ok = total_dudosa = total_err = 0
    t0 = time.time()

    for split in SPLITS:
        for subset in SUBSETS:
            src_dir = os.path.join(ROHU_DIR, split, subset)
            if not os.path.isdir(src_dir):
                print(f"[SKIP] {src_dir} no existe")
                continue
            out_sub = os.path.join(OUT_DIR, split, subset)
            os.makedirs(out_sub, exist_ok=True)

            files = sorted(f for f in os.listdir(src_dir) if f.lower().endswith(EXTS))
            job_args = [(os.path.join(src_dir, f), os.path.join(out_sub, f)) for f in files]

            ok = dudosa = err = 0
            with mp.Pool(workers) as pool:
                for fname, (status, score, crop) in zip(
                        files, pool.imap(_process_one, job_args, chunksize=4)):
                    rows.append({"split": split, "subset": subset, "archivo": fname,
                                 "score": f"{score:.3f}", "estado": status})
                    if status == "ok":
                        ok += 1
                    elif status == "dudosa":
                        dudosa += 1
                    else:
                        err += 1
                    if preview and crop is not None and len(preview_imgs) < 30:
                        preview_imgs.append((status, f"{split[:4]}/{subset[:4]}", fname, crop))

            print(f"[{split}/{subset}]  ok={ok}  dudosa={dudosa}  error={err}  -> {out_sub}/")
            total_ok += ok; total_dudosa += dudosa; total_err += err

    csv_path = os.path.join(OUT_DIR, "deteccion_scores_rohu.csv")
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["split", "subset", "archivo", "score", "estado"])
        wr.writeheader()
        wr.writerows(rows)

    elapsed = time.time() - t0
    print(f"\nTOTAL: ok={total_ok}  dudosa={total_dudosa}  error={total_err}  "
          f"({elapsed:.1f}s, {workers} workers)")
    print(f"Scores: {csv_path}")
    print(f"  (estado='dudosa' => score < {ROHU_MIN_SCORE}; revisar o excluir)")

    if preview and preview_imgs:
        _save_preview(preview_imgs)


def _save_preview(items, cols=6, cell=220):
    rows_n = (len(items) + cols - 1) // cols
    grid = Image.new("RGB",
                     (cols * cell + (cols - 1) * 4, rows_n * (cell + 30) + (rows_n - 1) * 4),
                     (230, 230, 230))
    draw = ImageDraw.Draw(grid)
    for i, (status, tag, fname, crop_bgr) in enumerate(items):
        pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        pil = pil.resize((cell, cell), Image.LANCZOS)
        col, row = i % cols, i // cols
        x = col * (cell + 4); y = row * (cell + 30) + 4
        grid.paste(pil, (x, y + 26))
        color = (20, 160, 100) if status == "ok" else (200, 60, 50)
        draw.rectangle([x, y, x + cell, y + 24], fill=color)
        draw.text((x + cell // 2, y + 12), f"{tag} [{status}]", fill=(255, 255, 255), anchor="mm")
    out = os.path.join(OUT_DIR, "preview_deteccion_rohu.jpg")
    grid.save(out, quality=90)
    print(f"Preview guardado: {out}")


def preview_single(path):
    """Corre el detector de Rohu sobre una imagen individual, guarda la
    visualizacion + el recorte, y da un veredicto ok/dudosa (debug/uso
    manual para fotos nuevas). Guarda en disco en vez de cv2.imshow porque
    este entorno no tiene display."""
    img = cv2.imread(path)
    if img is None:
        print("No se pudo abrir:", path); return
    det = detect_eye(img)
    if not det:
        print("SIN DETECCION: no se encontro ningun candidato a ojo en la imagen.")
        print("Verdicto: MAL -- revisar la foto (ojo no visible, muy oscura, o fuera de rango de radios).")
        return
    cx, cy, r, score = det
    ok = score >= ROHU_MIN_SCORE
    veredicto = "BIEN" if ok else "MAL"
    print(f"ojo en ({cx},{cy}) r={r} score={score:.3f}  (umbral ok: >= {ROHU_MIN_SCORE})")
    print(f"Verdicto: {veredicto} -- {'el recorte deberia mostrar el ojo centrado.' if ok else 'score bajo, revisar visualmente antes de usar este recorte.'}")
    vis = img.copy()
    color = (0, 200, 80) if ok else (0, 60, 220)
    cv2.circle(vis, (cx, cy), r, color, 3)
    out = os.path.splitext(os.path.basename(path))[0]
    cv2.imwrite(f"{out}_deteccion.jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(f"{out}_recorte.jpg", crop_eye(img, cx, cy, r, pad=ROHU_EYE_PAD))
    print(f"Guardado: {out}_deteccion.jpg (circulo verde=bien/rojo=mal) / {out}_recorte.jpg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--single", type=str, default=None)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    if args.single:
        preview_single(args.single)
    else:
        process_all(preview=args.preview, workers=args.workers)
