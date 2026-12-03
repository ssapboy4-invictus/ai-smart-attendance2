import csv
import json
import re
import threading
from datetime import datetime
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer


# -------------------------------------------------
# 1. PROJECT SETTINGS
# -------------------------------------------------

st.set_page_config(
    page_title="AI Smart Attendance",
    page_icon="📸",
    layout="wide",
)

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
FACES = DATA / "faces"
STUDENTS_FILE = DATA / "students.csv"
ATTENDANCE_FILE = DATA / "attendance.csv"
MODEL_FILE = DATA / "model.yml"
LABELS_FILE = DATA / "labels.json"

DATA.mkdir(parents=True, exist_ok=True)
FACES.mkdir(parents=True, exist_ok=True)

LOCK = threading.Lock()

STUDENT_COLUMNS = ["roll", "name"]
ATTENDANCE_COLUMNS = ["date", "time", "roll", "name", "status"]

# Create data files on first run.
if not STUDENTS_FILE.exists():
    pd.DataFrame(columns=STUDENT_COLUMNS).to_csv(
        STUDENTS_FILE, index=False
    )

if not ATTENDANCE_FILE.exists():
    pd.DataFrame(columns=ATTENDANCE_COLUMNS).to_csv(
        ATTENDANCE_FILE, index=False
    )


# -------------------------------------------------
# 2. LOAD STUDENT AND ATTENDANCE DATA
# -------------------------------------------------

def get_students():
    """Read roll numbers as strings so leading zeroes are preserved."""
    return pd.read_csv(
        STUDENTS_FILE,
        dtype={"roll": str, "name": str},
    ).fillna("")


def get_attendance():
    """Read attendance data while preserving roll numbers."""
    return pd.read_csv(
        ATTENDANCE_FILE,
        dtype={"date": str, "time": str, "roll": str,
               "name": str, "status": str},
    ).fillna("")


# -------------------------------------------------
# 3. FACE DETECTION
# -------------------------------------------------

CASCADE_PATH = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)
face_detector = cv2.CascadeClassifier(CASCADE_PATH)


def extract_face(image):
    """Return the largest detected face as a 200x200 grayscale image."""
    if image is None or image.size == 0:
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80),
    )

    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda item: item[2] * item[3])
    face = gray[y:y + h, x:x + w]
    return cv2.resize(face, (200, 200))


def get_recognizer():
    """Create an LBPH recognizer, with a clear error if contrib is missing."""
    if not hasattr(cv2, "face"):
        raise RuntimeError(
            "OpenCV Face module is missing. Install "
            "'opencv-contrib-python' instead of 'opencv-python'."
        )
    return cv2.face.LBPHFaceRecognizer_create()


# -------------------------------------------------
# 4. REGISTER STUDENT
# -------------------------------------------------

def register_student(roll, name, photos):
    roll = str(roll).strip()
    name = str(name).strip()

    if not re.fullmatch(r"[A-Za-z0-9_-]+", roll):
        return False, "Use only letters, numbers, hyphens or underscores in the roll number."

    if not name:
        return False, "Enter a student name."

    students = get_students()
    if roll in students["roll"].astype(str).values:
        return False, "This roll number is already registered."

    if not photos or len(photos) < 3:
        return False, "Upload at least 3 clear face photographs."

    folder = FACES / roll
    folder.mkdir(parents=True, exist_ok=True)

    # Remove old images in this folder before saving a new registration.
    for old_file in folder.glob("*.jpg"):
        old_file.unlink()

    saved = 0
    for photo in photos:
        raw_data = np.frombuffer(photo.getvalue(), dtype=np.uint8)
        image = cv2.imdecode(raw_data, cv2.IMREAD_COLOR)

        if image is None:
            continue

        face = extract_face(image)
        if face is None:
            continue

        filename = folder / f"{saved}.jpg"
        if cv2.imwrite(str(filename), face):
            saved += 1

    if saved < 3:
        for file_path in folder.glob("*.jpg"):
            file_path.unlink()
        return False, (
            "A face could not be detected in at least 3 photographs. "
            "Please upload clearer, front-facing photographs."
        )

    new_student = pd.DataFrame([{"roll": roll, "name": name}])
    new_student.to_csv(
        STUDENTS_FILE,
        mode="a",
        header=False,
        index=False,
    )

    return True, f"Student registered with {saved} face images."


# -------------------------------------------------
# 5. TRAIN FACE RECOGNITION MODEL
# -------------------------------------------------

def train_model():
    students = get_students()

    if len(students) < 2:
        return False, "Register at least 2 students before training."

    try:
        recognizer = get_recognizer()
    except RuntimeError as error:
        return False, str(error)

    training_faces = []
    training_labels = []
    labels = {}
    label_number = 0

    for _, student in students.iterrows():
        roll = str(student["roll"])
        folder = FACES / roll

        if not folder.exists():
            continue

        student_images = sorted(folder.glob("*.jpg"))
        usable_images = []

        for image_path in student_images:
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is not None:
                usable_images.append(cv2.resize(image, (200, 200)))

        if len(usable_images) < 3:
            continue

        labels[str(label_number)] = roll
        training_faces.extend(usable_images)
        training_labels.extend([label_number] * len(usable_images))
        label_number += 1

    if label_number < 2 or len(training_faces) < 6:
        return False, (
            "At least 2 students must each have 3 usable face photographs."
        )

    recognizer.train(
        training_faces,
        np.asarray(training_labels, dtype=np.int32),
    )
    recognizer.write(str(MODEL_FILE))

    with LABELS_FILE.open("w", encoding="utf-8") as file:
        json.dump(labels, file, indent=2)

    return True, "Face recognition model trained successfully."


# -------------------------------------------------
# 6. MARK ATTENDANCE
# -------------------------------------------------

def mark_attendance(roll, name, already_marked):
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    key = (today, str(roll))

    with LOCK:
        if key in already_marked:
            return

        with ATTENDANCE_FILE.open(
            "a", newline="", encoding="utf-8"
        ) as file:
            writer = csv.writer(file)
            writer.writerow([
                today,
                now.strftime("%H:%M:%S"),
                str(roll),
                str(name),
                "Present",
            ])

        already_marked.add(key)


# -------------------------------------------------
# 7. LIVE CAMERA PROCESSOR
# -------------------------------------------------

class AttendanceProcessor(VideoProcessorBase):
    def __init__(self):
        self.recognizer = get_recognizer()
        self.recognizer.read(str(MODEL_FILE))

        with LABELS_FILE.open("r", encoding="utf-8") as file:
            self.labels = json.load(file)

        students = get_students()
        self.student_data = {
            str(row["roll"]): str(row["name"])
            for _, row in students.iterrows()
        }

        attendance = get_attendance()
        today = datetime.now().strftime("%Y-%m-%d")
        self.already_marked = set()

        if not attendance.empty:
            today_records = attendance[
                attendance["date"].astype(str) == today
            ]
            for _, row in today_records.iterrows():
                self.already_marked.add(
                    (today, str(row["roll"]))
                )

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80),
        )

        for (x, y, w, h) in faces:
            face = gray[y:y + h, x:x + w]
            face = cv2.resize(face, (200, 200))

            label, confidence = self.recognizer.predict(face)
            roll = self.labels.get(str(label))

            # LBPH confidence is a distance: lower values are a closer match.
            # This threshold must be tested and calibrated with your own data.
            if (
                roll is not None
                and confidence < 65
                and roll in self.student_data
            ):
                name = self.student_data[roll]
                color = (0, 180, 0)
                display_text = f"{name} - PRESENT"
                mark_attendance(
                    roll, name, self.already_marked
                )
            else:
                color = (0, 0, 255)
                display_text = "UNKNOWN FACE"

            cv2.rectangle(
                image,
                (x, y),
                (x + w, y + h),
                color,
                2,
            )
            cv2.putText(
                image,
                display_text,
                (x, max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
            )

        return type(frame).from_ndarray(
            image,
            format="bgr24",
        )


# -------------------------------------------------
# 8. DASHBOARD
# -------------------------------------------------

st.title("📸 AI SMART ATTENDANCE SYSTEM")
st.markdown("### Student Attendance Using Face Recognition")
st.caption("Computer Vision | Artificial Intelligence | Live Camera")

students = get_students()
attendance = get_attendance()
today = datetime.now().strftime("%Y-%m-%d")

today_data = attendance[
    attendance["date"].astype(str) == today
]

present = (
    today_data["roll"].astype(str).nunique()
    if not today_data.empty else 0
)
total = len(students)
absent = max(total - present, 0)

col1, col2, col3 = st.columns(3)
col1.metric("👨‍🎓 Total Students", total)
col2.metric("✅ Present Today", present)
col3.metric("❌ Absent Today", absent)

st.divider()


# -------------------------------------------------
# 9. NAVIGATION TABS
# -------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "🏠 Dashboard",
    "➕ Register Student",
    "📷 Live Camera",
    "📊 Attendance Reports",
])


# TAB 1: DASHBOARD
with tab1:
    st.subheader("Today's Attendance")

    if today_data.empty:
        st.info("No attendance has been recorded today.")
    else:
        st.dataframe(today_data, use_container_width=True)

    if total > 0:
        st.subheader("Attendance Overview")
        chart_data = pd.DataFrame({
            "Category": ["Present", "Absent"],
            "Students": [present, absent],
        })
        st.bar_chart(chart_data.set_index("Category"))


# TAB 2: REGISTER STUDENT
with tab2:
    st.subheader("Register a New Student")
    st.write(
        "Enter the student's details and upload at least "
        "3 clear face photographs."
    )

    roll = st.text_input("Roll Number")
    name = st.text_input("Student Name")
    photos = st.file_uploader(
        "Upload Face Photographs",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )

    if st.button("Register Student"):
        if not roll.strip() or not name.strip() or not photos:
            st.error("Please complete all fields and upload photographs.")
        else:
            success, message = register_student(roll, name, photos)
            if success:
                st.success(message)
                st.rerun()
            else:
                st.error(message)

    st.divider()
    st.subheader("Train Face Recognition Model")
    st.write(
        "After registering at least 2 students, train the model "
        "using their photographs."
    )

    if st.button("🧠 Train AI Model"):
        with st.spinner("Training model..."):
            success, message = train_model()

        if success:
            st.success(message)
        else:
            st.error(message)


# TAB 3: LIVE CAMERA
with tab3:
    st.subheader("Live Face Recognition")
    st.write("Allow your browser to access the webcam.")

    if not MODEL_FILE.exists() or not LABELS_FILE.exists():
        st.warning(
            "Please register at least 2 students and train the model first."
        )
    else:
        try:
            webrtc_streamer(
                key="attendance-camera",
                video_processor_factory=AttendanceProcessor,
                rtc_configuration={
                    "iceServers": [
                        {"urls": ["stun:stun.l.google.com:19302"]}
                    ]
                },
                media_stream_constraints={
                    "video": {
                        "width": {"ideal": 320},
                        "height": {"ideal": 240},
                        "frameRate": {"ideal": 10, "max": 15},
                    },
                    "audio": False,
                },
                async_processing=True,
            )
            st.info(
                "Green box = recognized student. "
                "Red box = unrecognized face."
            )
        except Exception as error:
            st.error(f"Could not start the camera: {error}")


# TAB 4: ATTENDANCE REPORTS
with tab4:
    st.subheader("Attendance History")

    if attendance.empty:
        st.info("No attendance records available.")
    else:
        st.dataframe(attendance, use_container_width=True)
        st.divider()
        st.subheader("Download Excel Report")

        output = BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            attendance.to_excel(
                writer,
                sheet_name="Attendance",
                index=False,
            )
            students.to_excel(
                writer,
                sheet_name="Students",
                index=False,
            )

        st.download_button(
            label="📥 Download Attendance Excel",
            data=output.getvalue(),
            file_name="AI_Attendance_Report.xlsx",
            mime=(
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            ),
        )

st.divider()
st.caption("AI Smart Attendance System")

st.warning(
    "Privacy note: Face photographs are biometric data. Use this only "
    "with informed permission, keep the data secure, and provide a "
    "non-camera attendance option. Do not use this demo as the sole "
    "basis for official attendance decisions."
)
