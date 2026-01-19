
from flask import Flask, render_template, request, jsonify
import cv2, os, time
import face_recognition
import pandas as pd
from datetime import datetime
import numpy as np

app = Flask(__name__)

STUDENTS_DIR = "students"
PHOTO_DIR = "present_photos"
ATTENDANCE_DIR = "attendance"
REQUIRED_TIME = 60  # test mode

os.makedirs(PHOTO_DIR, exist_ok=True)
os.makedirs(ATTENDANCE_DIR, exist_ok=True)

status_data = {"message": "Idle"}

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/status")
def status():
    return jsonify(status_data)

@app.route("/start", methods=["POST"])
def start():
    subject = request.form["subject"]
    status_data["message"] = "Attendance running..."

    known_enc, known_ids = [], []

    for file in os.listdir(STUDENTS_DIR):
        img = face_recognition.load_image_file(os.path.join(STUDENTS_DIR, file))
        encs = face_recognition.face_encodings(img)
        if encs:
            known_enc.append(encs[0])
            known_ids.append(file.split("_")[0])

    if not known_enc:
        status_data["message"] = "No faces found"
        return "ERROR: No faces detected"

    presence = {r: 0 for r in known_ids}

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)

    start_time = time.time()

    while time.time() - start_time < REQUIRED_TIME:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_encs = face_recognition.face_encodings(rgb, face_recognition.face_locations(rgb))

        for enc in face_encs:
            dist = face_recognition.face_distance(known_enc, enc)
            idx = np.argmin(dist)
            if dist[idx] < 0.45:
                presence[known_ids[idx]] += 1

        status_data["message"] = f"Running... {int(time.time()-start_time)} sec"
        cv2.imshow("Attendance Camera (ESC to stop)", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    data = []
    for r, s in presence.items():
        data.append([r, subject, s//60, "Present" if s>=REQUIRED_TIME else "Absent"])

    df = pd.DataFrame(data, columns=["Roll","Subject","Minutes","Status"])
    filename = f"{ATTENDANCE_DIR}/{subject}_{datetime.now().date()}.xlsx"
    df.to_excel(filename, index=False)

    status_data["message"] = "Attendance completed"
    return "Attendance completed"

if __name__ == "__main__":
    app.run(debug=True)
