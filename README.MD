# 🦺 HSE Monitoring System

**AI-Powered Safety Monitoring dengan YOLO11 dan Face Recognition untuk deteksi PPE dan attendance tracking otomatis.**

## 📋 Overview

HSE Monitoring System adalah aplikasi yang menggabungkan:
- ✅ **PPE Detection**: Deteksi helmet dan safety vest menggunakan YOLO11
- 👤 **Face Recognition**: Identifikasi pekerja menggunakan DeepFace  
- 📊 **Attendance Logging**: Pencatatan kehadiran otomatis ke MySQL
- 🎥 **Live Monitoring**: Web interface untuk monitoring real-time

## 🚀 Installation

### 1. Clone Repository
```bash
git clone <your-repo-url>
cd hse
```

### 2. Setup Virtual Environment
```bash
# Windows
python -m venv hse_env
hse_env\Scripts\activate

# Linux/macOS
python3 -m venv hse_env
source .\hse_env\bin\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Setup Database
```sql
-- Create MySQL database
CREATE DATABASE hse_monitoring;
```

## ⚙️ Configuration

### 1. Environment Variables (.env)
```env
DB_USERNAME=username
DB_PASSWORD=password
DB_HOST=localhost
DB_PORT=3306
DB_NAME=hse_monitoring
```
Or just copy from .env.example

### 2. Download YOLO Model
- Place your trained HSE model as `models/hse_model.pt`

## 📖 Usage

### 1. Initialize Database
```bash
python seeder.py
```

### 2. Run Application
```bash
streamlit run main.py
```
Browser akan terbuka di `http://localhost:8501`

### 3. Add Employee Face
1. Go to **"📸 Tambah Wajah"** tab
2. Select **"-- Tambah Employee Baru --"**
3. Enter name (contoh: `john_doe`)
4. Click **"📹 Nyalakan Kamera"**
5. Position face in frame
6. Click **"📸 Ambil Foto"**
7. Click **"💾 Simpan Wajah"**

### 4. Start Live Monitoring
1. Go to **"📹 Live Monitoring"** tab
2. Click **"▶️ Mulai Live Monitoring"**
3. Monitor PPE compliance dan face recognition

## 📁 File Structure
```
hse/
├── main.py              # Main Streamlit app
├── hse.py               # Core detection engine  
├── database.py          # Database operations
├── config.py            # Configuration
├── seeder.py            # Database seeder
├── models/              # YOLO models
│   └── hse_model.pt
├── known_faces/         # Employee photos
└── logs/                # CSV backup
    └── attendance.csv
```

## 🔧 Key Features

### PPE Detection
- **YOLO11-based** person, helmet, vest detection
- **Real-time processing** dengan confidence threshold
- **PPE compliance check** dengan overlap detection

### Face Recognition  
- **DeepFace integration** dengan multiple models
- **Binary embedding storage** di MySQL
- **Cosine similarity** untuk matching

### Attendance System
- **Duplicate prevention** - 1 attendance per day
- **MySQL primary storage** dengan CSV backup
- **Toast notifications** untuk feedback

### Smart Tracking
- **Last person logic** - avoid spam recognition
- **Cooldown system** - recognize setiap 30 frames
- **Session state tracking** untuk performance

## ⚙️ Configuration Options

### config.py
```python
# Model Settings
MODEL_PATH = 'models/hse_model.pt'
FACE_MODEL = 'ArcFace'  # ArcFace, Facenet, VGG-Face

# Detection Thresholds
CONFIDENCE_THRESHOLD = 0.3    # YOLO confidence
OVERLAP_THRESHOLD = 0.3       # PPE overlap
FACE_THRESHOLD = 0.8         # Face recognition

# Performance
TARGET_FPS = 30
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
```

## 🗃️ Database Schema

### Employees Table
```sql
CREATE TABLE employees (
    id INT PRIMARY KEY AUTO_INCREMENT,
    name VARCHAR(100) NOT NULL,
    face_embedding LONGBLOB,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
);
```

### Attendance Table
```sql
CREATE TABLE attendance (
    id INT PRIMARY KEY AUTO_INCREMENT,
    employee_id INT NOT NULL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (employee_id) REFERENCES employees(id)
);
```

## 🔧 Troubleshooting

### Common Issues

**Camera tidak bisa akses:**
```python
# Try different camera index
camera = cv2.VideoCapture(1)  # Instead of 0
```

**Database connection error:**
```bash
# Check MySQL service
# Verify .env credentials
# Ensure database exists
```

**Slow face recognition:**
```python
# Use faster model
FACE_MODEL = 'FaceNet'  # Instead of ArcFace
```

## 📊 Performance Tips

### Hardware
- **GPU**: NVIDIA untuk acceleration
- **RAM**: 8GB minimum, 16GB recommended
- **CPU**: Multi-core untuk parallel processing

### Software  
- **Reduce frame size** untuk faster processing
- **Use SSD** untuk faster model loading
- **Close unnecessary apps** saat monitoring

## 🤝 API Usage

### Core Functions
```python
from hse import SimpleHSE
from database import *

# Initialize system
hse = SimpleHSE()

# Detection
persons, helmets, vests = hse.detect_objects(frame)
ppe_complete = hse.check_ppe_complete(person_box, helmets, vests)
person_name = hse.recognize_face(frame, person_box)

# Database operations
employee = get_or_create_employee(name, face_embedding)
attendance = create_attendance_by_name(name)
```

## 📄 Dependencies

### Core Libraries
- `streamlit` - Web interface
- `ultralytics` - YOLO implementation  
- `deepface` - Face recognition
- `opencv-python` - Computer vision
- `sqlalchemy` - Database ORM
- `pymysql` - MySQL connector

### Supporting Libraries
- `numpy` - Array operations
- `pandas` - Data manipulation
- `opencv` - Image processing
- `python-dotenv` - Environment variables

## 🔄 Version Info

**Current Version**: 1.0
- Real-time PPE detection
- Face recognition dengan database storage
- Smart tracking dan cooldown system
- Streamlit web interface
- MySQL integration dengan CSV backup

## 📞 Support

Untuk issues dan questions:
1. Check troubleshooting section
2. Review configuration settings  
3. Check database connection
4. Verify camera permissions

---

**Built for workplace safety monitoring** 🦺✨