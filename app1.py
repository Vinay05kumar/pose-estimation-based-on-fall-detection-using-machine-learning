import sys
import os
import cv2
import numpy as np
import joblib
from flask import Flask, request, render_template, session, flash
from werkzeug.utils import secure_filename
from flask_mysqldb import MySQL
import MySQLdb.cursors
import mediapipe as mp
from tensorflow.keras.models import load_model

# -----------------------------------------------------------
# Flask APP
# -----------------------------------------------------------
app = Flask(__name__)
app.secret_key = "1a2b3c4d5e"

# Database
app.config['MYSQL_HOST'] = 'localhost'
app.config['MYSQL_USER'] = 'root'
app.config['MYSQL_PASSWORD'] = ''
app.config['MYSQL_DB'] = 'accounts'
mysql = MySQL(app)

# -----------------------------------------------------------
# LOAD ML MODELS
# -----------------------------------------------------------
model = load_model("pose_classifier_model.h5")
label_encoder = joblib.load("label_encoder.pkl")

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


# -----------------------------------------------------------
# KEYPOINT EXTRACTION
# -----------------------------------------------------------
def extract_keypoints_from_frame(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    with mp_pose.Pose(static_image_mode=True) as pose:
        results = pose.process(frame_rgb)

        if not results.pose_landmarks:
            return None

        keypoints = []
        for lm in results.pose_landmarks.landmark:
            keypoints.extend([lm.x, lm.y, lm.visibility])

        keypoints = np.array(keypoints)
        keypoints = keypoints / np.max(keypoints)
        return keypoints.reshape(1, -1)


# -----------------------------------------------------------
# PREDICT CLASS
# -----------------------------------------------------------
def predict_frame(frame):
    keypoints = extract_keypoints_from_frame(frame)
    if keypoints is None:
        return None, None
    probs = model.predict(keypoints)
    label = np.argmax(probs, axis=1)[0]
    decoded = label_encoder.inverse_transform([label])[0]
    return decoded, probs[0]


# -----------------------------------------------------------
# POSTURE SUGGESTION
# -----------------------------------------------------------
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180 else angle


def suggest(frame):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
        results = pose.process(rgb)

    feedback = []
    if not results.pose_landmarks:
        return ["No pose detected"], frame

    lm = results.pose_landmarks.landmark

    # Keypoints
    left_shoulder = [lm[mp_pose.PoseLandmark.LEFT_SHOULDER].x,
                     lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y]
    right_shoulder = [lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].x,
                      lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].y]
    left_hip = [lm[mp_pose.PoseLandmark.LEFT_HIP].x,
                lm[mp_pose.PoseLandmark.LEFT_HIP].y]
    left_knee = [lm[mp_pose.PoseLandmark.LEFT_KNEE].x,
                 lm[mp_pose.PoseLandmark.LEFT_KNEE].y]
    left_ear = [lm[mp_pose.PoseLandmark.LEFT_EAR].x,
                lm[mp_pose.PoseLandmark.LEFT_EAR].y]

    # Angles
    neck_angle = calculate_angle(left_ear, left_shoulder, left_hip)
    back_angle = calculate_angle(left_shoulder, left_hip, left_knee)
    shoulder_diff = abs(left_shoulder[1] - right_shoulder[1])

    if neck_angle < 150:
        feedback.append("Lift your head!")
    if back_angle < 165:
        feedback.append("Straighten your back!")
    if shoulder_diff > 0.02:
        feedback.append("Keep shoulders level!")

    if not feedback:
        feedback.append("Good posture!")

    # Draw landmarks
    mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    return feedback, frame


# -----------------------------------------------------------
# ROUTES
# -----------------------------------------------------------
@app.route("/", methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        if 'username' in request.form and 'password' in request.form:
            username = request.form['username']
            password = request.form['password']

            cursor = mysql.connection.cursor(MySQLdb.cursors.DictCursor)
            cursor.execute("SELECT * FROM accounts WHERE username=%s AND password=%s",
                           (username, password))
            account = cursor.fetchone()

            if account:
                session['loggedin'] = True
                session['username'] = username
                return render_template("index.html")
            else:
                flash("Invalid username/password!", 'danger')
    return render_template("login.html")


@app.route("/register", methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        if "username" in request.form and "password" in request.form and "email" in request.form:
            uname = request.form['username']
            pwd = request.form['password']
            email = request.form['email']

            cursor = mysql.connection.cursor(MySQLdb.cursors.DictCursor)
            cursor.execute("SELECT * FROM accounts WHERE username=%s", (uname,))
            account = cursor.fetchone()

            if account:
                flash("Account exists!", 'danger')
            else:
                cursor.execute("INSERT INTO accounts VALUES (%s,%s,%s)",
                               (uname, email, pwd))
                mysql.connection.commit()
                flash("Registration successful!", 'success')
                return render_template("login.html")
    return render_template("login.html")


@app.route("/home")
def home():
    return render_template("index.html")


# -----------------------------------------------------------
# MAIN PREDICTION ROUTE
# -----------------------------------------------------------
@app.route("/predict", methods=['POST'])
def predict():
    if 'file' not in request.files or request.files['file'].filename == "":
        # --------------------------
        # REAL-TIME WEBCAM
        # --------------------------
        cap = cv2.VideoCapture(0)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            label, _ = predict_frame(frame)
            feedback, frame = suggest(frame)

            cv2.putText(frame, f"Posture: {label}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

            y = 80
            for f in feedback:
                cv2.putText(frame, f, (20, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
                y += 30

            cv2.imshow("Real-Time Pose", frame)
            if cv2.waitKey(1) == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        return "Real-time session ended"

    # --------------------------
    # FILE UPLOADED
    # --------------------------
    file = request.files['file']
    basepath = os.path.dirname(__file__)
    filepath = os.path.join(basepath, "static/uploads", secure_filename(file.filename))
    file.save(filepath)

    ext = file.filename.lower().split(".")[-1]

    # ---------------------------------------------------
    # IMAGE
    # ---------------------------------------------------
    if ext in ["jpg", "jpeg", "png"]:
        img = cv2.imread(filepath)
        label, _ = predict_frame(img)
        feedback, out = suggest(img)
        cv2.imwrite("static/output.jpg", out)

        return render_template("result.html",
                               fname=file.filename,
                               rclass=label,
                               res=feedback)

    # ---------------------------------------------------
    # VIDEO
    # ---------------------------------------------------
    elif ext in ["mp4", "avi", "mov"]:
        cap = cv2.VideoCapture(filepath)
        out_path = "static/output_video.avi"
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        w = int(cap.get(3))
        h = int(cap.get(4))
        out_writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            label, _ = predict_frame(frame)
            feedback, frame = suggest(frame)

            cv2.putText(frame, f"Posture: {label}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

            out_writer.write(frame)

        cap.release()
        out_writer.release()

        return render_template("result.html",
                               fname=file.filename,
                               videopath=out_path)

    else:
        return "Unsupported file format!"


# -----------------------------------------------------------
if __name__ == "__main__":
    app.run(port=5001, debug=True, host="0.0.0.0")
