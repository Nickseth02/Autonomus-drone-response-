''' from ultralytics import YOLO
import cv2

# Load pretrained model (downloads automatically on first run, ~6MB)
model = YOLO("yolov8n.pt")  # 'n' = nano, fastest for testing

# Run detection on your video
video_path = "truck accident.mp4"
cap = cv2.VideoCapture(video_path)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO on the frame
    results = model(frame, device="mps")  # 'mps' uses Apple Silicon GPU

    # Draw detections on frame
    annotated_frame = results[0].plot()

    # Show the frame
    cv2.imshow("YOLOv8 Detection", annotated_frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows() '''

''' from ultralytics import YOLO
import cv2
import time
import json

alert_log = []
last_alert_time = {}
ALERT_COOLDOWN_SECONDS = 5
CONFIDENCE_THRESHOLD = 0.5
CROWD_THRESHOLD = 5

INCIDENT_CLASSES = {
    "person": "potential_incident",
    "car": "suspicious_vehicle",
    "truck": "suspicious_vehicle",
    "backpack": "abandoned_object",
    "suitcase": "abandoned_object",
    "handbag": "abandoned_object",
}

model = YOLO("yolov8s.pt")
video_path = "truck accident.mp4"
cap = cv2.VideoCapture(video_path)
frame_number = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_number += 1
    results = model(frame, device="mps", verbose=False)
    detections = results[0].boxes
    person_count = 0
    alerts = []

    for box in detections:
        confidence = float(box.conf[0])
        class_id = int(box.cls[0])
        class_name = model.names[class_id]

        if confidence < CONFIDENCE_THRESHOLD:
            continue

        if class_name == "person":
            person_count += 1

        if class_name in INCIDENT_CLASSES:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            alerts.append({
                "type": INCIDENT_CLASSES[class_name],
                "class": class_name,
                "confidence": round(confidence, 2),
                "bbox": [x1, y1, x2, y2],
                "frame": frame_number,
                "timestamp": round(time.time(), 2)
            })

    if person_count >= CROWD_THRESHOLD:
        alerts.append({
            "type": "crowd_gathering",
            "class": "person",
            "confidence": 1.0,
            "count": person_count,
            "frame": frame_number,
            "timestamp": round(time.time(), 2)
        })

    for alert in alerts:
        incident_type = alert["type"]
        current_time = time.time()

        if incident_type in last_alert_time:
            if current_time - last_alert_time[incident_type] < ALERT_COOLDOWN_SECONDS:
                continue

        last_alert_time[incident_type] = current_time
        print(f"[ALERT] Frame {frame_number} | {alert['type']} | "
              f"Class: {alert['class']} | Confidence: {alert['confidence']}")

        alert_log.append(alert)
        with open("alerts.json", "w") as f:
            json.dump(alert_log, f, indent=2)

    annotated_frame = results[0].plot()
    cv2.imshow("YOLOv8 Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()'''

from severity import calculate_severity
from ultralytics import YOLO
import cv2
import time
import json
import threading

def check_collision(boxes, class_names, threshold=50):
    """
    Detects potential collision between vehicles in the same frame.
    Returns collision alert if two vehicles are within threshold pixels of each other.
    """
    vehicle_classes = {"car", "truck", "bus", "motorcycle"}
    vehicles = []

    for box in boxes:
        confidence = float(box.conf[0])
        class_id = int(box.cls[0])
        class_name = class_names[class_id]

        if confidence < CONFIDENCE_THRESHOLD:
            continue

        if class_name in vehicle_classes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) // 2  # center x
            cy = (y1 + y2) // 2  # center y
            vehicles.append({
                "class": class_name,
                "bbox": [x1, y1, x2, y2],
                "center": (cx, cy),
                "confidence": round(confidence, 2)
            })

    # Check every pair of vehicles
    collisions = []
    for i in range(len(vehicles)):
        for j in range(i + 1, len(vehicles)):
            v1 = vehicles[i]
            v2 = vehicles[j]

            # Calculate distance between centers
            dx = v1["center"][0] - v2["center"][0]
            dy = v1["center"][1] - v2["center"][1]
            distance = (dx**2 + dy**2) ** 0.5

            # Check bounding box overlap
            b1 = v1["bbox"]
            b2 = v2["bbox"]
            overlap_x = max(0, min(b1[2], b2[2]) - max(b1[0], b2[0]))
            overlap_y = max(0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
            overlap_area = overlap_x * overlap_y

            is_collision = overlap_area > 0 or distance < threshold

            if is_collision:
                # Severity based on overlap
                if overlap_area > 5000:
                    fatal_level = "CRITICAL"
                    fatal_score = 10
                    fatal_reason = "Direct impact — large overlap detected"
                elif overlap_area > 1000:
                    fatal_level = "HIGH"
                    fatal_score = 8
                    fatal_reason = "Significant contact between vehicles"
                elif overlap_area > 0:
                    fatal_level = "HIGH"
                    fatal_score = 7
                    fatal_reason = "Minor contact detected"
                else:
                    fatal_level = "MEDIUM"
                    fatal_score = 5
                    fatal_reason = f"Vehicles dangerously close ({int(distance)}px apart)"

                collisions.append({
                    "vehicle_1": v1["class"],
                    "vehicle_2": v2["class"],
                    "overlap_area": overlap_area,
                    "distance": round(distance, 1),
                    "fatal_level": fatal_level,
                    "fatal_score": fatal_score,
                    "fatal_reason": fatal_reason
                })

    return collisions

model = YOLO("yolov8s.pt")

# Must match camera IDs in app.py
CAMERA_CONFIGS = [
    {
        "id": "CAM_01",
        "name": "Shivajinagar Junction",
        "lat": 18.5308,
        "lng": 73.8474,
        "video": "truck accident.mp4",
        "zone": "high_traffic"
    },
    # Add more cameras here as you get more videos
    # {
    #     "id": "CAM_02",
    #     "name": "Koregaon Park Entry",
    #     "lat": 18.5362,
    #     "lng": 73.8938,
    #     "video": "crowd_video.mp4",
    #     "zone": "commercial"
    # },
]

INCIDENT_CLASSES = {
    "person": "potential_incident",
    "car": "suspicious_vehicle",
    "truck": "suspicious_vehicle",
    "backpack": "abandoned_object",
    "suitcase": "abandoned_object",
    "handbag": "abandoned_object",
}

CONFIDENCE_THRESHOLD = 0.5
CROWD_THRESHOLD = 5
ALERT_COOLDOWN_SECONDS = 5

# Shared alert log across all camera threads
alert_log = []
alert_log_lock = threading.Lock()
last_alert_time = {}


def process_camera(camera):
    """Runs detection on a single camera feed in its own thread"""
    cam_id = camera["id"]
    cam_name = camera["name"]
    cam_lat = camera["lat"]
    cam_lng = camera["lng"]
    video_path = camera["video"]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video for {cam_name}: {video_path}")
        return

    frame_number = 0
    print(f"[INFO] Starting detection on {cam_name}")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            # Loop the video
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        frame_number += 1
        results = model(frame, device="mps", verbose=False)
        detections = results[0].boxes
        person_count = 0
        frame_alerts = []

        for box in detections:
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            class_name = model.names[class_id]

            if confidence < CONFIDENCE_THRESHOLD:
                continue

            if class_name == "person":
                person_count += 1
            
            if class_name in INCIDENT_CLASSES:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                severity = calculate_severity({
                    "type": INCIDENT_CLASSES[class_name],
                    "confidence": round(confidence, 2),
                    "zone": camera["zone"],
                    "bbox": [x1, y1, x2, y2]
                })
                frame_alerts.append({
                    "type": INCIDENT_CLASSES[class_name],
                    "class": class_name,
                    "confidence": round(confidence, 2),
                    "bbox": [x1, y1, x2, y2],
                    "frame": frame_number,
                    "timestamp": round(time.time(), 2),
                    "camera_id": cam_id,
                    "camera_name": cam_name,
                    "lat": cam_lat,
                    "lng": cam_lng,
                    "zone": camera["zone"],
                    "severity_score": severity["score"],
                    "severity_label": severity["label"],
                    "severity_color": severity["color"],
                    "severity_reasons": severity["reasons"]
                })
                
                # ── Collision Detection ──────────────────────────────
        collisions = check_collision(detections, model.names)
        for collision in collisions:
            frame_alerts.append({
                "type": "collision_detected",
                "class": f"{collision['vehicle_1']}+{collision['vehicle_2']}",
                "confidence": 1.0,
                "bbox": [0, 0, 100, 100],
                "frame": frame_number,
                "timestamp": round(time.time(), 2),
                "camera_id": cam_id,
                "camera_name": cam_name,
                "lat": cam_lat,
                "lng": cam_lng,
                "zone": camera["zone"],
                "severity_score": collision["fatal_score"],
                "severity_label": collision["fatal_level"],
                "severity_color": "#ff0000" if collision["fatal_score"] >= 8 else "#ff9800",
                "severity_reasons": [
                    f"Collision: {collision['vehicle_1']} vs {collision['vehicle_2']}",
                    collision["fatal_reason"],
                    f"Overlap area: {collision['overlap_area']}px²",
                    f"Distance between vehicles: {collision['distance']}px"
                ],
                "collision_details": collision
            })
            
        if person_count >= CROWD_THRESHOLD:
            severity = calculate_severity({
                "type": "crowd_gathering",
                "confidence": 1.0,
                "zone": camera["zone"],
                "bbox": [0, 0, 100, 100],
                "count": person_count
            })
            frame_alerts.append({
                "type": "crowd_gathering",
                "class": "person",
                "confidence": 1.0,
                "count": person_count,
                "frame": frame_number,
                "timestamp": round(time.time(), 2),
                "camera_id": cam_id,
                "camera_name": cam_name,
                "lat": cam_lat,
                "lng": cam_lng,
                "zone": camera["zone"],
                "severity_score": severity["score"],
                "severity_label": severity["label"],
                "severity_color": severity["color"],
                "severity_reasons": severity["reasons"]
            })

        for alert in frame_alerts:
            cooldown_key = f"{cam_id}_{alert['type']}"
            current_time = time.time()

            if cooldown_key in last_alert_time:
                if current_time - last_alert_time[cooldown_key] < ALERT_COOLDOWN_SECONDS:
                    continue

            last_alert_time[cooldown_key] = current_time

            print(f"[ALERT] {cam_name} | {alert['type']} | "
                  f"{alert['class']} | {alert['confidence']}")

            with alert_log_lock:
                alert_log.append(alert)
                with open("alerts.json", "w") as f:
                    json.dump(alert_log, f, indent=2)

        # Save annotated frame as image for dashboard to serve
        annotated_frame = results[0].plot()
        cv2.imwrite(f"frame_{cam_id}.jpg", annotated_frame)

    cap.release()


def main():
    threads = []
    for camera in CAMERA_CONFIGS:
        t = threading.Thread(target=process_camera, args=(camera,))
        t.daemon = True
        threads.append(t)
        t.start()

    # Keep main thread alive
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[INFO] Shutting down detection...")


if __name__ == "__main__":
    main()