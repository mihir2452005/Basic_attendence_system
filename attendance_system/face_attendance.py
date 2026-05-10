# streamlit_face_attendance.py
# Single-file Streamlit app for Offline Face Recognition Attendance System
# Uses OpenCV (opencv-contrib-python), numpy, pandas

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from datetime import datetime
from PIL import Image
import io

# ----------------- Config -----------------
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "dataset"
TRAINER_FILE = BASE_DIR / "trainer.yml"
LABELS_FILE = BASE_DIR / "labels.pickle"
ATTENDANCE_FILE = BASE_DIR / "attendance.csv"
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
NUM_SAMPLES = 20  # used when uploading multiple images via uploader
IMAGE_SIZE = (200, 200)
CONFIDENCE_THRESHOLD = 65

# ----------------- Utilities -----------------

def ensure_dirs():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not ATTENDANCE_FILE.exists():
        pd.DataFrame(columns=["ID", "Name", "Date", "Time"]).to_csv(ATTENDANCE_FILE, index=False)


def save_uploaded_image(img_bytes: bytes, name: str, sid: str):
    """Save an uploaded or captured image into dataset/Name_ID/ as numbered jpgs."""
    folder = DATA_DIR / f"{name}_{sid}"
    folder.mkdir(parents=True, exist_ok=True)
    # create a unique filename
    existing = list(folder.glob("*.jpg"))
    n = len(existing) + 1
    img = Image.open(io.BytesIO(img_bytes)).convert("L")  # grayscale
    img = img.resize(IMAGE_SIZE)
    img_path = folder / f"{n}.jpg"
    img.save(img_path)
    return str(img_path)


def load_images_and_labels():
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    current_id = 0
    label_ids = {}
    y_labels = []
    x_train = []

    for person_dir in DATA_DIR.iterdir():
        if not person_dir.is_dir():
            continue
        label = person_dir.name
        if label in label_ids:
            id_ = label_ids[label]
        else:
            id_ = current_id
            label_ids[label] = id_
            current_id += 1

        for img_path in person_dir.glob("*.jpg"):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            faces = face_cascade.detectMultiScale(img, scaleFactor=1.1, minNeighbors=4)
            if len(faces) == 0:
                roi = img
            else:
                x, y, w, h = faces[0]
                roi = img[y:y+h, x:x+w]
            roi_resized = cv2.resize(roi, IMAGE_SIZE)
            x_train.append(roi_resized)
            y_labels.append(id_)

    return x_train, y_labels, label_ids


def train_model():
    x_train, y_labels, label_ids = load_images_and_labels()
    if not x_train:
        st.error("No training images found. Register at least one student first.")
        return False
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(x_train, np.array(y_labels))
    recognizer.save(str(TRAINER_FILE))
    with open(LABELS_FILE, "wb") as f:
        pickle.dump(label_ids, f)
    st.success("Training complete. Model and labels saved.")
    st.write("Label IDs:")
    for name, idx in label_ids.items():
        st.write(f"{idx}: {name}")
    return True


def load_recognizer_and_labels():
    if not TRAINER_FILE.exists() or not LABELS_FILE.exists():
        st.error("Trainer or labels not found. Train the model first.")
        return None, None
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(TRAINER_FILE))
    with open(LABELS_FILE, "rb") as f:
        labels = pickle.load(f)
    id_to_name = {v: k for k, v in labels.items()}
    return recognizer, id_to_name


def mark_attendance(student_id: str, student_name: str):
    ensure_dirs()
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    df = pd.read_csv(ATTENDANCE_FILE)
    # Ensure ID is treated as string for accurate comparison
    df["ID"] = df["ID"].astype(str)
    already = df[(df["ID"] == str(student_id)) & (df["Date"] == date_str)]
    if not already.empty:
        return False
    new_row = {"ID": str(student_id), "Name": student_name, "Date": date_str, "Time": time_str}
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(ATTENDANCE_FILE, index=False)
    return True


def recognize_from_image(image: Image.Image, recognizer, id_to_name):
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    img = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    results = []
    for (x, y, w, h) in faces:
        roi = gray[y:y+h, x:x+w]
        roi_resized = cv2.resize(roi, IMAGE_SIZE)
        label_id, confidence = recognizer.predict(roi_resized)
        if confidence < CONFIDENCE_THRESHOLD:
            name_label = id_to_name.get(label_id, "Unknown")
            if "_" in name_label:
                name, sid = name_label.rsplit("_", 1)
            else:
                name, sid = name_label, name_label
            marked = mark_attendance(sid, name)
            results.append({"box": (x, y, w, h), "name": name, "id": sid, "confidence": float(confidence), "marked": marked})
        else:
            results.append({"box": (x, y, w, h), "name": "Unknown", "id": None, "confidence": float(confidence), "marked": False})
    return results, img


# ----------------- Streamlit UI -----------------

st.set_page_config(page_title="Face Attendance (Streamlit)", layout="wide")
st.title("📸 Face Recognition Attendance System — Streamlit App")

ensure_dirs()

menu = st.sidebar.selectbox("Choose action", ["Register Student", "Train Model", "Recognize & Mark Attendance", "View Attendance", "Export Attendance"]) 

if menu == "Register Student":
    st.header("Register New Student")
    st.write("You can either upload images or use the camera input. Register at least 5-20 images for better accuracy.")
    col1, col2 = st.columns(2)
    with col1:
        name = st.text_input("Student Name (no spaces recommended)")
        sid = st.text_input("Student ID")
        uploaded_files = st.file_uploader("Upload images (multiple allowed)", accept_multiple_files=True, type=["jpg","jpeg","png"])
        if st.button("Save Uploaded Images"):
            if not name or not sid:
                st.error("Provide both Name and ID")
            elif not uploaded_files:
                st.error("Upload at least one image file")
            else:
                saved = 0
                for f in uploaded_files:
                    img_bytes = f.read()
                    save_uploaded_image(img_bytes, name, sid)
                    saved += 1
                st.success(f"Saved {saved} images for {name}_{sid}")
    with col2:
        st.write("Or capture a photo using your device camera:")
        img_file = st.camera_input("Take a photo")
        if img_file is not None:
            if st.button("Save Captured Photo"):
                if not name or not sid:
                    st.error("Provide Name and ID before saving")
                else:
                    img_bytes = img_file.getvalue()
                    p = save_uploaded_image(img_bytes, name, sid)
                    st.success(f"Saved captured image to {p}")

    st.info("After registering students, go to 'Train Model' to create the recognizer.")

elif menu == "Train Model":
    st.header("Train LBPH Recognizer")
    st.write("This will read the dataset/ folder and train the LBPH recognizer. Make sure you registered students first.")
    if st.button("Start Training"):
        with st.spinner("Training model... this may take a few seconds"):
            ok = train_model()
            if ok:
                st.balloons()

elif menu == "Recognize & Mark Attendance":
    st.header("Recognize Faces & Mark Attendance")
    st.write("Use camera to capture a frame or upload a photo to recognize faces and mark attendance in attendance.csv (one mark per student per date).")
    recognizer, id_to_name = load_recognizer_and_labels()
    if recognizer is None:
        st.stop()

    col1, col2 = st.columns(2)
    with col1:
        img_file = st.camera_input("Take a photo for recognition")
        uploaded = st.file_uploader("Or upload a photo", type=["jpg","png","jpeg"])
        if st.button("Recognize From Camera"):
            if img_file is None:
                st.error("No camera image captured")
            else:
                image = Image.open(img_file)
                results, img_arr = recognize_from_image(image, recognizer, id_to_name)
                st.image(img_arr, caption="Captured Image", use_container_width=True)
                if not results:
                    st.info("No faces detected")
                else:
                    for r in results:
                        if r["name"] != "Unknown":
                            msg = f"Recognized {r['name']} (ID: {r['id']}) — confidence: {r['confidence']:.1f}"
                            if r["marked"]:
                                st.success(msg + " — Attendance marked")
                            else:
                                st.info(msg + " — Already marked today")
                        else:
                            st.warning(f"Unknown face — confidence: {r['confidence']:.1f}")

        if st.button("Recognize From Upload"):
            if uploaded is None:
                st.error("No uploaded image")
            else:
                image = Image.open(uploaded)
                results, img_arr = recognize_from_image(image, recognizer, id_to_name)
                st.image(img_arr, caption="Uploaded Image", use_container_width=True)
                if not results:
                    st.info("No faces detected")
                else:
                    for r in results:
                        if r["name"] != "Unknown":
                            msg = f"Recognized {r['name']} (ID: {r['id']}) — confidence: {r['confidence']:.1f}"
                            if r["marked"]:
                                st.success(msg + " — Attendance marked")
                            else:
                                st.info(msg + " — Already marked today")
                        else:
                            st.warning(f"Unknown face — confidence: {r['confidence']:.1f}")

    with col2:
        st.write("Tips to improve accuracy:")
        st.markdown("- Register 10-20 images per student with varied angles and lighting.")
        st.markdown("- Use good lighting and plain background when capturing images.")
        st.markdown("- Retrain the model after adding new students.")

elif menu == "View Attendance":
    st.header("Attendance Log")
    if ATTENDANCE_FILE.exists():
        df = pd.read_csv(ATTENDANCE_FILE)
        st.dataframe(df)
        # simple filtering
        col1, col2 = st.columns(2)
        with col1:
            sid_filter = st.text_input("Filter by ID (exact)")
        with col2:
            date_filter = st.text_input("Filter by Date (YYYY-MM-DD)")
        if st.button("Apply Filters"):
            df2 = df.copy()
            if sid_filter:
                df2 = df2[df2["ID"] == sid_filter]
            if date_filter:
                df2 = df2[df2["Date"] == date_filter]
            st.dataframe(df2)
    else:
        st.info("No attendance records yet.")

elif menu == "Export Attendance":
    st.header("Export Attendance")
    if ATTENDANCE_FILE.exists():
        df = pd.read_csv(ATTENDANCE_FILE)
        st.download_button("Download CSV", data=df.to_csv(index=False).encode('utf-8'), file_name="attendance.csv", mime="text/csv")
        try:
            import io
            towrite = io.BytesIO()
            with pd.ExcelWriter(towrite, engine="xlsxwriter") as writer:
                df.to_excel(writer, index=False, sheet_name="Attendance")
            towrite.seek(0)
            st.download_button("Download Excel", data=towrite, file_name="attendance.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        except Exception as e:
            st.error(f"Excel export failed: {e}")
    else:
        st.info("No attendance data to export.")

st.sidebar.markdown("---")
st.sidebar.write("Made with ❤️ — LBPH + OpenCV (no dlib required)")

# End of file
