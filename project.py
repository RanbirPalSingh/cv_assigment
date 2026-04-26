
from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

# COCO class names used by YOLO
target_classes = [  
    "person",
    "cell phone",   # mobile
    "laptop",
    "book",
    "knife",
    "fork"
]
# Give image path here
image_path = "test.jpg"   # replace with your image name
# Read image
image = cv2.imread(r"C:\Users\asus\Pictures\Screenshots\Screenshot 2026-04-26 190126.png")
if image is None:
    print("Error: Image not found. Check file path.")
    exit()
# Run YOLO detection
results = model(image)
found = False
# Draw detections
for result in results:
    boxes = result.boxes
    for box in boxes:
        cls_id = int(box.cls[0])
        class_name = model.names[cls_id]
        if class_name in target_classes:
            found = True
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            label = f"{class_name} {conf:.2f}"
            print(f"Detected: {class_name} (Confidence: {conf:.2f})")
            # Draw rectangle
            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )
            # Put label
            cv2.putText(
                image,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
if not found:
    print("No valid object detected.")
# Show output image
cv2.imshow("YOLO Object Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()