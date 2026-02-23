import os
import cv2
from ultralytics import YOLO

def procesar_lote_completo(input_base_path, output_base_path, model_path):
    print("Cargando modelo YOLO entrenado...")
    model = YOLO(model_path)

    extensions_validas = ('.jpg', '.jpeg', '.png', '.bmp')
    total_imagenes = 0
    total_botellas_detectadas = 0

    print(f"\nEscaneando imágenes en: {input_base_path}")
    print(f"Resultados se guardarán en: {output_base_path}\n")

    for root, dirs, files in os.walk(input_base_path):
        for file in files:
            if file.lower().endswith(extensions_validas):
                total_imagenes += 1

                ruta_img = os.path.join(root, file)

                # replicar estructura de carpetas
                rel_path = os.path.relpath(root, input_base_path)
                ruta_salida_dir = os.path.join(output_base_path, rel_path)
                os.makedirs(ruta_salida_dir, exist_ok=True)

                ruta_salida_img = os.path.join(ruta_salida_dir, file)

                try:
                    results = model.predict(
                        ruta_img,
                        conf=0.25,
                        verbose=False
                    )

                    result = results[0]
                    found_bottle = False
                    max_score = 0.0

                    for box in result.boxes:
                        cls_id = int(box.cls[0])
                        label = model.names[cls_id]
                        score = float(box.conf[0])

                        if label == "bottle":
                            found_bottle = True
                            if score > max_score:
                                max_score = score

                    img_annotated = result.plot()
                    cv2.imwrite(ruta_salida_img, img_annotated)

                    estado = "✅ BOTELLA" if found_bottle else "⚠️ NADA"
                    score_str = f"({max_score:.2f})" if found_bottle else ""
                    print(f"[{total_imagenes}] {estado} {score_str} -> {file}")

                    if found_bottle:
                        total_botellas_detectadas += 1

                except Exception as e:
                    print(f"❌ Error procesando {file}: {e}")

    print("\n" + "=" * 40)
    print("RESUMEN FINAL – 3er TEST (YOLO FINE-TUNED)")
    print(f"Imágenes procesadas: {total_imagenes}")
    print(f"Imágenes con botella detectada: {total_botellas_detectadas}")
    print(f"Resultados guardados en: {output_base_path}")
    print("=" * 40)


if __name__ == "__main__":
    input_folder = r"C:\Users\Usuario\Downloads\Prototipo reconocimiento visual\PRUEBA"
    output_folder = r"C:\Users\Usuario\Downloads\Prototipo YOLO\3erTest"
    model_path = r"C:\Users\Usuario\Downloads\Prototipo YOLO\entrenamientos\yolov8n_botella_ft2\weights\best.pt"

    if os.path.exists(input_folder) and os.path.exists(model_path):
        procesar_lote_completo(input_folder, output_folder, model_path)
    else:
        print("❌ Error: ruta de entrada o modelo no encontrado")
