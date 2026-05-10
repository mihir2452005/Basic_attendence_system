# Face Recognition Attendance System

A professional, offline attendance system powered by **Streamlit**, **OpenCV**, and **LBPH (Local Binary Patterns Histograms)**. This application allows users to register students, train a recognition model, and mark attendance automatically via facial recognition.

## 🚀 Features

-   **Student Registration**: Capture photos via web camera or upload multiple images to build a dataset.
-   **Model Training**: Train an LBPH recognizer on the collected dataset with a single click.
-   **Face Recognition**: Recognize registered students from live camera input or uploaded photos.
-   **Automatic Attendance**: Logs attendance (ID, Name, Date, Time) into a CSV file.
-   **Attendance Management**: View, filter, and export attendance logs to CSV or Excel.
-   **Offline Operation**: No internet connection required for recognition or data storage.

## 🛠️ Technology Stack

-   **Frontend**: [Streamlit](https://streamlit.io/)
-   **Computer Vision**: [OpenCV](https://opencv.org/) (specifically `opencv-contrib-python` for LBPH)
-   **Data Handling**: [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/)
-   **Storage**: CSV/Excel, Local YAML/Pickle files

## 📦 Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/mihir2452005/Basic_attendence_system.git
    cd Basic_attendence_system
    ```

2.  **Create a virtual environment** (recommended):
    ```bash
    python -m venv venv
    venv\Scripts\activate  # On Windows
    source venv/bin/activate  # On Linux/Mac
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## 🏃 How to Run

Navigate to the `attendance_system` directory and launch the Streamlit app:

```bash
cd attendance_system
streamlit run face_attendance.py
```

## 📖 Usage Guide

1.  **Register Student**:
    -   Enter the student's Name and ID.
    -   Upload 10-20 clear photos or use the "Take a photo" feature.
    -   Click "Save Images".
2.  **Train Model**:
    -   Navigate to "Train Model".
    -   Click "Start Training". This creates `trainer.yml` and `labels.pickle`.
3.  **Recognize & Mark Attendance**:
    -   Use the camera or upload a photo.
    -   The system will identify the person and mark their attendance if recognized with high confidence.
4.  **View & Export**:
    -   Check the "View Attendance" tab for logs.
    -   Download data in CSV or Excel format from the "Export Attendance" tab.

## 📈 Planned Improvements

-   [ ] **Real-time Recognition**: Implement live video stream processing for faster marking.
-   [ ] **Advanced Models**: Integrate Deep Learning models (FaceNet, InsightFace) for superior accuracy.
-   [ ] **Admin Security**: Add login authentication for registration and training modules.
-   [ ] **Dashboard**: Add visual analytics (charts/graphs) for attendance trends.
-   [ ] **Database Integration**: Migrate from CSV to SQL for better scalability.

## 👨‍💻 Author

**Mihir Patel**
- GitHub: [mihir2452005](https://github.com/mihir2452005)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---
Made with ❤️ by [Mihir Patel](https://github.com/mihir2452005)
