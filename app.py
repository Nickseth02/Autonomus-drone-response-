from flask import Flask, jsonify
from flask_cors import CORS
import json
import time
import math
import threading

app = Flask(__name__)
CORS(app)

# ─── Simulated Drones ────────────────────────────────────────────
# These are your 4 drones sitting idle at base positions
# Using Pune coordinates since that's your city
drones = [
    {"id": "D1", "name": "Drone 1", "lat": 18.5204, "lng": 73.8567, "status": "idle", "battery": 95},
    {"id": "D2", "name": "Drone 2", "lat": 18.5314, "lng": 73.8446, "status": "idle", "battery": 88},
    {"id": "D3", "name": "Drone 3", "lat": 18.5094, "lng": 73.8678, "status": "idle", "battery": 92},
    {"id": "D4", "name": "Drone 4", "lat": 18.5414, "lng": 73.8767, "status": "idle", "battery": 79},
]

# Each camera has a fixed GPS location in Pune
CAMERAS = [
    {
        "id": "CAM_01",
        "name": "Shivajinagar Junction",
        "lat": 18.5308,
        "lng": 73.8474,
        "video": "truck accident.mp4",
        "zone": "high_traffic"
    },
    {
        "id": "CAM_02", 
        "name": "Koregaon Park Entry",
        "lat": 18.5362,
        "lng": 73.8938,
        "video": "crowd_video.mp4",
        "zone": "commercial"
    },
    {
        "id": "CAM_03",
        "name": "Hinjewadi IT Park Gate",
        "lat": 18.5912,
        "lng": 73.7389,
        "video": "suspicious_vehicle.mp4",
        "zone": "restricted"
    },
    {
        "id": "CAM_04",
        "name": "Pune Railway Station",
        "lat": 18.5284,
        "lng": 73.8742,
        "video": "station_feed.mp4",
        "zone": "public"
    },
]
@app.route("/cameras")
def get_cameras():
    return jsonify(CAMERAS)

# Tracks active drone missions
active_missions = []

# ─── Helper: Haversine Distance ──────────────────────────────────
def haversine(lat1, lng1, lat2, lng2):
    R = 6371  # Earth radius in km
    d_lat = math.radians(lat2 - lat1)
    d_lng = math.radians(lng2 - lng1)
    a = math.sin(d_lat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(d_lng/2)**2
    return R * 2 * math.asin(math.sqrt(a))

# ─── Helper: Find nearest idle drone ─────────────────────────────
def find_nearest_drone(incident_lat, incident_lng):
    nearest = None
    min_dist = float("inf")
    for drone in drones:
        if drone["status"] == "idle":
            dist = haversine(drone["lat"], drone["lng"], incident_lat, incident_lng)
            if dist < min_dist:
                min_dist = dist
                nearest = drone
    return nearest, min_dist

# ─── Helper: Simulate drone movement ─────────────────────────────
def simulate_drone_movement(drone, target_lat, target_lng, mission_id):
    steps = 30  # Move in 30 steps
    start_lat = drone["lat"]
    start_lng = drone["lng"]

    for i in range(1, steps + 1):
        time.sleep(1)  # 1 second per step
        # Interpolate position
        drone["lat"] = start_lat + (target_lat - start_lat) * (i / steps)
        drone["lng"] = start_lng + (target_lng - start_lng) * (i / steps)
        drone["battery"] = max(0, drone["battery"] - 0.3)

    drone["status"] = "on-site"

    # After 10 seconds on site, return to base
    time.sleep(10)
    drone["status"] = "returning"

    # Return to original base
    for i in range(1, steps + 1):
        time.sleep(1)
        drone["lat"] = target_lat + (start_lat - target_lat) * (i / steps)
        drone["lng"] = target_lng + (start_lng - target_lng) * (i / steps)

    drone["lat"] = start_lat
    drone["lng"] = start_lng
    drone["status"] = "idle"

# ─── Routes ──────────────────────────────────────────────────────

@app.route("/alerts")
def get_alerts():
    try:
        with open("alerts.json", "r") as f:
            alerts = json.load(f)
    except FileNotFoundError:
        alerts = []
    # Return only latest 30, sorted by severity
    alerts_sorted = sorted(alerts, key=lambda x: x.get("severity_score", 0), reverse=True)
    return jsonify(alerts_sorted[:30])


@app.route("/drones")
def get_drones():
    return jsonify(drones)


@app.route("/dispatch/<int:alert_index>")
def dispatch_drone(alert_index):
    try:
        with open("alerts.json", "r") as f:
            alerts = json.load(f)
    except FileNotFoundError:
        return jsonify({"error": "No alerts found"}), 404

    if alert_index >= len(alerts):
        return jsonify({"error": "Alert index out of range"}), 400

    alert = alerts[alert_index]

    # Simulate incident geolocation
    # In real system this comes from camera GPS mapping
    # For now, randomize slightly around Pune center
    import random
    incident_lat = 18.5204 + random.uniform(-0.02, 0.02)
    incident_lng = 73.8567 + random.uniform(-0.02, 0.02)

    drone, distance = find_nearest_drone(incident_lat, incident_lng)

    if drone is None:
        return jsonify({"error": "No idle drones available"}), 503

    drone["status"] = "dispatched"
    eta_seconds = int(distance / 0.05 * 60)  # Rough ETA calculation

    # Run drone movement in background thread
    thread = threading.Thread(
        target=simulate_drone_movement,
        args=(drone, incident_lat, incident_lng, alert_index)
    )
    thread.daemon = True
    thread.start()

    return jsonify({
        "message": f"{drone['name']} dispatched",
        "drone_id": drone["id"],
        "incident": alert["type"],
        "destination": {"lat": incident_lat, "lng": incident_lng},
        "distance_km": round(distance, 2),
        "eta_seconds": eta_seconds
    })


@app.route("/status")
def status():
    return jsonify({"status": "online", "timestamp": time.time()})


if __name__ == "__main__":
    app.run(debug=True, port=5050)