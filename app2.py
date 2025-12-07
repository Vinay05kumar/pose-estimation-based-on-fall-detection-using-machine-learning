import os
import cv2
import numpy as np
import joblib
import datetime
from flask import Flask, request, render_template, session, flash
from werkzeug.utils import secure_filename
from flask_mysqldb import MySQL
import MySQLdb.cursors
import mediapipe as mp
from tensorflow.keras.models import load_model

import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders

def sendemail():
    fromaddr = "info@srktechsmg.com"
    toaddr = "vinaykumar20040605@gmail.com"

    # Main container
    msg = MIMEMultipart()
    msg['From'] = fromaddr
    msg['To'] = toaddr
    msg['Subject'] = "Fall Notification"

    # Email body (text message)
    msg.attach(MIMEText("Fall detected please watch video attached", 'plain'))

    # Attachment
    filename = "static/fall_recordings/fall.avi"
    with open(filename, "rb") as attachment:
        p = MIMEBase('application', 'octet-stream')
        p.set_payload(attachment.read())
        encoders.encode_base64(p)
        p.add_header('Content-Disposition', f"attachment; filename={filename}")
        msg.attach(p)

    # SMTP
    s = smtplib.SMTP('mail.srktechsmg.com', 587)
    s.starttls()
    s.login(fromaddr, "Shiva@0625")
    s.sendmail(fromaddr, toaddr, msg.as_string())
    s.quit()

    print("email sent")
# -----------------------------------------------------------
# Flask APP
# -----------------------------------------------------------
app = Flask(__name__)
app.secret_key = "1a2b3c4d5e"

# DB Config
app.config['MYSQL_HOST'] = 'localhost'
app.config['MYSQL_USER'] = 'root'
app.config['MYSQL_PASSWORD'] = ''
app.config['MYSQL_DB'] = 'accounts'
mysql = MySQL(app)

# -----------------------------------------------------------
# LOAD MODELS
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
# PREDICT ONE FRAME
# -----------------------------------------------------------
def predict_frame(frame):
    kps = extract_keypoints_from_frame(frame)
    if kps is None:
        return None, None

    probs = model.predict(kps)
    label = np.argmax(probs, axis=1)[0]
    decoded = label_encoder.inverse_transform([label])[0]
    return decoded, probs[0]

# -----------------------------------------------------------
# POSTURE SUGGESTION SYSTEM
# -----------------------------------------------------------
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180 / np.pi)
    return 360 - angle if angle > 180 else angle

def suggest(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
        results = pose.process(rgb)

    if not results.pose_landmarks:
        return ["No pose detected"], frame

    lm = results.pose_landmarks.landmark
    feedback = []

    # Get keypoints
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

    # Check angles
    neck_angle = calculate_angle(left_ear, left_shoulder, left_hip)
    back_angle = calculate_angle(left_shoulder, left_hip, left_knee)
    shoulder_diff = abs(left_shoulder[1] - right_shoulder[1])

    if neck_angle < 150:
        feedback.append("Lift your head!")
    if back_angle < 165:
        feedback.append("Straighten your back!")
    if shoulder_diff > 0.02:
        feedback.append("Shoulders not level!")

    if not feedback:
        feedback.append("Good posture!")

    # Draw pose
    mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    return feedback, frame

# -----------------------------------------------------------
# LOGIN ROUTES
# -----------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == 'POST':
        uname = request.form.get("username")
        pwd = request.form.get("password")

        cursor = mysql.connection.cursor(MySQLdb.cursors.DictCursor)
        cursor.execute("SELECT * FROM accounts WHERE username=%s AND password=%s",
                       (uname, pwd))
        acc = cursor.fetchone()

        if acc:
            session['loggedin'] = True
            session['username'] = uname
            return render_template("index.html")
        else:
            flash("Incorrect username or password!", "danger")

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == 'POST':
        uname = request.form.get("username")
        pwd = request.form.get("password")
        email = request.form.get("email")

        cursor = mysql.connection.cursor(MySQLdb.cursors.DictCursor)
        cursor.execute("SELECT * FROM accounts WHERE username=%s", (uname,))
        acc = cursor.fetchone()

        if acc:
            flash("Account already exists!", "danger")
        else:
            cursor.execute("INSERT INTO accounts VALUES (%s, %s, %s)",
                           (uname, email, pwd))
            mysql.connection.commit()
            flash("Registered successfully!", "success")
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
    uploaded = request.files.get("file")

    # ======================================================
    # REAL-TIME CAMERA MODE (NO FILE UPLOADED)
    # ======================================================
    if uploaded is None or uploaded.filename == "":
        cap = cv2.VideoCapture(0)

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0:
            fps = 30

        recording = False
        video_writer = None
        frames_to_record = int(20 * fps)  # 20 seconds
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            label, _ = predict_frame(frame)
            feedback, frame = suggest(frame)
            classnames=['fall','none','none','none','none','none','none']
            try:
                label=classnames[label]
            except:
                print("")

            # Draw label
            cv2.putText(frame, f"Posture: {label}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

            # ---------------------------------------------------
            # START RECORDING IF FALL DETECTED
            # ---------------------------------------------------
            if label == "fall" and not recording:
                recording = True
                frame_count = 0

                if not os.path.exists("static/fall_recordings"):
                    os.makedirs("static/fall_recordings")

                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = f"static/fall_recordings/fall.avi"

                fourcc = cv2.VideoWriter_fourcc(*"XVID")
                h, w = frame.shape[:2]
                video_writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

                print(f"[INFO] Fall detected → recording started: {output_path}")

            # ---------------------------------------------------
            # WRITE VIDEO IF RECORDING
            # ---------------------------------------------------
            if recording:
                video_writer.write(frame)
                frame_count += 1
                if frame_count >= frames_to_record:
                    recording = False
                    video_writer.release()
                    print("[INFO] Recording stopped (20 seconds).")

            cv2.imshow("Real-Time Pose", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        try:
            video_writer.release()
        except:
            pass
        cv2.destroyAllWindows()
        return render_template("result.html",
                               fname=uploaded.filename,
                               rclass=label,
                               res=feedback)

    # ======================================================
    # FILE UPLOADED → IMAGE / VIDEO
    # ======================================================
    basepath = os.path.dirname(__file__)
    filepath = os.path.join(basepath, "static/uploads", secure_filename(uploaded.filename))
    uploaded.save(filepath)

    ext = uploaded.filename.lower().split(".")[-1]

    # ----------------- IMAGE -----------------
    if ext in ["jpg", "jpeg", "png"]:
        img = cv2.imread(filepath)
        label, _ = predict_frame(img)
        print(label)
        feedback, out = suggest(img)
        classnames=['fall','none','none','none','none','none','none']
        try:
            label=classnames[label]
        except:
            print("")
        cv2.imwrite("static/output.jpg", out)

        return render_template("result.html",
                               fname=uploaded.filename,
                               rclass=label,
                               res=feedback)

    # ----------------- VIDEO -----------------
    elif ext in ["mp4", "avi", "mov"]:
        cap = cv2.VideoCapture(filepath)

        out_path = "static/output_video.avi"
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        if fps == 0:
            fps = 30

        w = int(cap.get(3))
        h = int(cap.get(4))
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            label, _ = predict_frame(frame)
            feedback, frame = suggest(frame)
            print(label)
            classnames=['fall','none','none','none','none','none','none']
            try:
                label=classnames[label]
            except:
                print()

            cv2.putText(frame, f"Posture: {label}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)
            cv2.imshow('Falling Frame',frame)
            cv2.waitKey(1)
            writer.write(frame)

        cap.release()
        writer.release()

        return render_template("index.html",
                               fname=uploaded.filename,
                               videopath=out_path)

    else:
        return "Unsupported file format"


# -----------------------------------------------------------
if __name__ == "__main__":
    app.run(port=5001, debug=True, host="0.0.0.0")
