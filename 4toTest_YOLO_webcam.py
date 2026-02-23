import cv2
from ultralytics import YOLO

def main():
    # Ruta al modelo entrenado
    model_path = r"C:\Users\Usuario\Downloads\Prototipo YOLO\entrenamientos\yolov8n_botella_ft5\weights\best.pt"
    
    print("Cargando modelo YOLO fine-tuned...")
    model = YOLO(model_path)

    # Abrir cámara (0 = webcam laptop)
    cap = cv2.VideoCapture(1)

    if not cap.isOpened():
        print("❌ No se pudo abrir la cámara")
        return

    print("📷 Cámara iniciada. Presiona 'q' para salir.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ No se pudo leer frame de la cámara")
            break

        # Inferencia YOLO
        results = model.predict(
            source=frame,
            conf=0.3,        # podés subir a 0.4 luego
            imgsz=640,
            verbose=False
        )

        result = results[0]

        # Dibujar resultados
        annotated_frame = result.plot()

        # Mostrar ventana
        cv2.imshow("YOLOv8 Bottle Detection - Webcam", annotated_frame)

        # Salir con 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("🛑 Cámara cerrada.")

if __name__ == "__main__":
    main()
