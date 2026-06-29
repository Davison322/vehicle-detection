import cv2
import torch
from ultralytics import YOLO

CAR = 2
VIDEO = "testdata/carshighway.mp4"
OUT = "testdata/cars_annotated.mp4"

device = "mps" if torch.backends.mps.is_available() else "cpu"
model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()

writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

results = model.track(
    source=VIDEO,
    classes=[CAR],
    device=device,
    persist=True,
    stream=True,
    verbose=False,
)

car_ids = set()
for res in results:
    annotated = res.plot(line_width=1, font_size=4)

    if res.boxes is not None and res.boxes.id is not None:
        car_ids.update(res.boxes.id.int().tolist())

    cv2.putText(annotated, f"cars: {len(car_ids)}", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    writer.write(annotated)
    cv2.imshow("cars", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

writer.release()
cv2.destroyAllWindows()
print(f"Unique cars: {len(car_ids)}")
print(f"Video saved: {OUT}")