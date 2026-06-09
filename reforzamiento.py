import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import tkinter as tk
from tkinter import filedialog
import os, time

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam

IMG_SIZE   = (224, 224)
MODEL_PATH = "modelo_upds.h5"
CLASES     = ["Sin logo", "Logo UPDS"]

def obtener_fuente(tam):
    rutas = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
        "C:/Windows/Fonts/verdanab.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
    ]
    for r in rutas:
        try:
            return ImageFont.truetype(r, int(tam))
        except:
            continue
    return ImageFont.load_default()

def hacer_logo():
    w, h = 224, 224

    br = int(np.random.randint(220, 256))
    bg = int(np.random.randint(220, 256))
    bb = int(np.random.randint(220, 256))
    img  = Image.new("RGB", (w, h), (br, bg, bb))
    draw = ImageDraw.Draw(img)

    azul = (27, 47, 110)
    tam  = int(np.random.randint(50, 86))
    font = obtener_fuente(tam)

    bbox = draw.textbbox((0, 0), "UPDS", font=font)
    tw = int(bbox[2] - bbox[0])
    th = int(bbox[3] - bbox[1])

    margen = 15
    rango_x = max(1, w - tw - margen * 2)
    rango_y = max(1, h - th - margen * 2)
    tx = margen + int(np.random.randint(0, rango_x))
    ty = margen + int(np.random.randint(0, rango_y))

    draw.text((tx, ty), "UPDS", fill=azul, font=font)

    ang = float(np.random.uniform(-4.0, 4.0))
    img = img.rotate(ang, fillcolor=(br, bg, bb))

    arr = np.array(img)

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr

def hacer_no_logo():
    w, h = 224, 224
    tipo = int(np.random.randint(0, 4))

    if tipo == 0:
        arr = np.random.randint(50, 256, (h, w, 3), dtype=np.uint8)

    elif tipo == 1:
        r = int(np.random.randint(50, 256))
        g = int(np.random.randint(50, 256))
        b = int(np.random.randint(50, 256))
        arr = np.full((h, w, 3), 0, dtype=np.uint8)
        arr[:, :, 0] = r
        arr[:, :, 1] = g
        arr[:, :, 2] = b

    elif tipo == 2:
        cr = int(np.random.randint(200, 256))
        img  = Image.new("RGB", (w, h), (cr, cr, cr))
        draw = ImageDraw.Draw(img)
        font = obtener_fuente(int(np.random.randint(20, 50)))
        palabras = ["UMSA", "UAB", "EMI", "UAGRM", "NUR", "UCB", "UNIFRANZ"]
        n = int(np.random.randint(2, 6))
        for _ in range(n):
            px = int(np.random.randint(0, 150))
            py = int(np.random.randint(0, 170))
            idx = int(np.random.randint(0, len(palabras)))
            fr = int(np.random.randint(0, 180))
            fg = int(np.random.randint(0, 180))
            fb = int(np.random.randint(0, 180))
            draw.text((px, py), palabras[idx], fill=(fr, fg, fb), font=font)
        arr = np.array(img, dtype=np.uint8)

    else:
        cr = int(np.random.randint(150, 230))
        cg = int(np.random.randint(150, 230))
        cb = int(np.random.randint(150, 230))
        img  = Image.new("RGB", (w, h), (cr, cg, cb))
        draw = ImageDraw.Draw(img)
        n = int(np.random.randint(3, 8))
        for _ in range(n):
            x1 = int(np.random.randint(0, 160))
            y1 = int(np.random.randint(0, 160))
            fr = int(np.random.randint(0, 200))
            fg = int(np.random.randint(0, 200))
            fb = int(np.random.randint(0, 200))
            draw.rectangle([x1, y1, x1 + 50, y1 + 50], fill=(fr, fg, fb))
        arr = np.array(img, dtype=np.uint8)

    return np.clip(arr, 0, 255).astype(np.uint8)

def generar_dataset(n=250):
    print(f"  Generando {n * 2} imagenes de entrenamiento")
    imagenes = []
    etiquetas = []

    for i in range(n):
        img_neg = hacer_no_logo()
        img_pos = hacer_logo()

        assert img_neg.shape == (224, 224, 3), f"Shape incorrecto no-logo: {img_neg.shape}"
        assert img_pos.shape == (224, 224, 3), f"Shape incorrecto logo: {img_pos.shape}"
        imagenes.append(img_neg.astype(np.float32))
        etiquetas.append(0.0)
        imagenes.append(img_pos.astype(np.float32))
        etiquetas.append(1.0)
        if (i + 1) % 50 == 0:
            print(f"  {(i + 1) * 2}/{n * 2} completadas")

    X = np.stack(imagenes, axis=0).astype(np.float32)  
    y = np.array(etiquetas, dtype=np.float32)           

    X = preprocess_input(X)

    idx = np.random.permutation(len(X))
    X   = X[idx]
    y   = y[idx]

    split = int(len(X) * 0.8)
    Xtr,  Xval  = X[:split],  X[split:]
    ytr,  yval  = y[:split],  y[split:]

    print(f"  Train: {len(Xtr)} | Validacion: {len(Xval)}")
    print(f"  X dtype: {Xtr.dtype}  y dtype: {ytr.dtype}")
    return Xtr, Xval, ytr, yval

def crear_modelo():
    base = MobileNetV2(weights="imagenet", include_top=False,
                       input_shape=(224, 224, 3))
    base.trainable = False
    x   = GlobalAveragePooling2D()(base.output)
    x   = Dense(128, activation="relu")(x)
    x   = Dropout(0.3)(x)
    out = Dense(1, activation="sigmoid")(x)
    modelo = Model(base.input, out)
    modelo.compile(optimizer=Adam(learning_rate=1e-4),
                   loss="binary_crossentropy",
                   metrics=["accuracy"])
    return modelo

def entrenar():
    print("\n  [ entrenando]")
    Xtr, Xval, ytr, yval = generar_dataset(250)

    modelo = crear_modelo()

    modelo.fit(
        Xtr, ytr,
        epochs=12,
        batch_size=16,
        validation_data=(Xval, yval),
        verbose=1
    )

    _, acc = modelo.evaluate(Xval, yval, verbose=0)
    modelo.save(MODEL_PATH)
    print(f"\n  Accuracy : {acc * 100:.1f}%")
    print(f"  Modelo guardado: {MODEL_PATH}")
    print("  Accion completada.\n")

def predecir(modelo, frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(rgb, IMG_SIZE)
    arr = np.expand_dims(img.astype(np.float32), axis=0)
    arr = preprocess_input(arr)
    prob  = float(modelo.predict(arr, verbose=0)[0][0])
    clase = 1 if prob >= 0.5 else 0
    conf  = prob if clase == 1 else 1.0 - prob
    return CLASES[clase], conf
 


def dibujar(frame, etiqueta, conf):
    h, w  = frame.shape[:2]
    es    = (etiqueta == "Logo UPDS")
    color = (0, 150, 0) if es else (30, 30, 200)
    cv2.rectangle(frame, (4, 4), (w - 4, h - 4), color, 4)
    texto = "LOGO UPDS DETECTADO" if es else "SIN LOGO UPDS"
    cv2.rectangle(frame, (4, h - 38), (w - 4, h - 4), color, -1)
    cv2.putText(frame, texto, (10, h - 18),
                cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Conf: {conf * 100:.1f}%", (w - 130, h - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return frame

def camara():
    if not os.path.exists(MODEL_PATH):
        print("   Primero entrena el modelo (opcion 1).\n")
        return
    modelo   = load_model(MODEL_PATH)
    cap      = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("  No se detecto camara.\n")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("  S = Capturar   Q = Salir")
    guardado = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        etiqueta, conf = predecir(modelo, frame)
        resultado = dibujar(frame.copy(), etiqueta, conf)
        cv2.putText(resultado, "S=Capturar  Q=Salir",
                    (10, resultado.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        cv2.imshow("Deteccion Logo UPDS", resultado)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("s"):
            guardado = f"captura_{int(time.time())}.png"
            cv2.imwrite(guardado, resultado)
            print(f"  Captura guardada: {guardado}")
    cap.release()
    cv2.destroyAllWindows()
    if guardado:
        mostrar(guardado)
    print("  Accion completada.\n")

def buscar_imagen():
    if not os.path.exists(MODEL_PATH):
        print("  [!] Primero entrena el modelo (opcion 1).\n")
        return
    modelo = load_model(MODEL_PATH)
    root   = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    ruta = filedialog.askopenfilename(
        title="Selecciona una imagen con logo UPDS",
        filetypes=[("Imagenes", "*.png *.jpg *.jpeg *.bmp *.webp")]
    )
    root.destroy()
    if not ruta:
        print("  No se selecciono ninguna imagen.\n")
        return
    frame = cv2.imread(ruta)
    if frame is None:
        print("   No se pudo leer la imagen.\n")
        return
    etiqueta, conf = predecir(modelo, frame)
    resultado = dibujar(frame.copy(), etiqueta, conf)
    salida = "resultado_" + os.path.basename(ruta)
    cv2.imwrite(salida, resultado)
    print(f"\n  Imagen   : {os.path.basename(ruta)}")
    print(f"  Resultado: {etiqueta}")
    print(f"  Confianza: {conf * 100:.1f}%")
    print(f"  Guardado : {salida}")
    mostrar(salida, etiqueta, conf)
    print("  Accion completada.\n")

def mostrar(ruta, etiqueta=None, conf=None):
    img = cv2.imread(ruta)
    if img is None:
        return 
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.imshow(img_rgb)
    ax.axis("off")
    if etiqueta and conf is not None:
        color  = "green" if etiqueta == "logo UPDS" else "red"
        titulo = f"{etiqueta}  Confianza: {conf * 100:.1f}%"
        ax.set_title(titulo, fontsize=13, fontweight="bold", color=color)
    else:
        ax.set_title("deteccion logo UPDS", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()

def main():
    while True:
        print("detectar logo UPDS")
  
        print("  1 Entrenar modelo")
        print("  2 Detectar con camara")
        print("  3 Buscar imagen")
        print("  4 Salir")
        op = input("  Opcion: ").strip()
        if   op == "1": entrenar()
        elif op == "2": camara()
        elif op == "3": buscar_imagen()
        elif op == "4": print("\n  .\n"); break
        else:           print("  Opcion no valida.\n")

if __name__ == "__main__":
    main()
