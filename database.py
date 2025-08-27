from sqlalchemy import create_engine, Column, Integer, String, DateTime, Text, ForeignKey, text, func, LargeBinary
from sqlalchemy.orm import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from sqlalchemy.exc import OperationalError, ProgrammingError
from datetime import datetime
from config import DATABASE_URL
import logging
import numpy as np
import json

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ✅ FIX: Parse database URL dengan error handling
try:
    import urllib.parse
    parsed_url = urllib.parse.urlparse(DATABASE_URL)
    
    # Extract components dengan validation
    if not parsed_url.scheme or not parsed_url.hostname:
        raise ValueError("Invalid DATABASE_URL format")
    
    db_name = parsed_url.path.lstrip('/') if parsed_url.path else None
    
    # Build base URL tanpa database name
    base_url = f"{parsed_url.scheme}://"
    if parsed_url.username:
        base_url += parsed_url.username
        if parsed_url.password:
            base_url += f":{parsed_url.password}"
        base_url += "@"
    base_url += parsed_url.hostname
    if parsed_url.port:
        base_url += f":{parsed_url.port}"
    
    logger.info(f"Database name: {db_name}")
    logger.info(f"Base URL: {base_url}")
    
except Exception as e:
    logger.error(f"Error parsing DATABASE_URL: {e}")
    logger.error(f"DATABASE_URL format harus: mysql://user:password@host:port/database")
    db_name = None
    base_url = None

Base = declarative_base()

# Model Employee
class Employee(Base):
    __tablename__ = "employees"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False, index=True)
    face_embedding = Column(LargeBinary)  # ✅ UBAH: dari Text ke LargeBinary untuk binary data
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())
    
    # Relationship
    attendances = relationship("Attendance", back_populates="employee")
    
    def __repr__(self):
        return f"<Employee(id={self.id}, name='{self.name}')>"

# Model Attendance
class Attendance(Base):
    __tablename__ = "attendance"
    
    id = Column(Integer, primary_key=True, index=True)
    employee_id = Column(Integer, ForeignKey('employees.id'), nullable=False)
    timestamp = Column(DateTime, default=datetime.now)
    
    # Relationship ke Employee
    employee = relationship("Employee")
    
    def __repr__(self):
        return f"<Attendance(employee_id={self.employee_id}, timestamp='{self.timestamp}')>"

def create_database_if_not_exists():
    """Create database if it doesn't exist"""
    # ✅ FIX: Check parsing hasil dulu
    if not base_url or not db_name:
        logger.error("DATABASE_URL parsing gagal! Tidak bisa membuat database.")
        return False
    
    try:
        # Connect tanpa specify database name
        logger.info(f"Connecting to: {base_url}")
        temp_engine = create_engine(base_url)
        
        with temp_engine.connect() as conn:
            # Check if database exists
            result = conn.execute(text(f"SHOW DATABASES LIKE '{db_name}'"))
            if not result.fetchone():
                logger.info(f"Database '{db_name}' tidak ditemukan. Membuat database baru...")
                conn.execute(text(f"CREATE DATABASE {db_name}"))
                logger.info(f"Database '{db_name}' berhasil dibuat!")
            else:
                logger.info(f"Database '{db_name}' sudah ada.")
        
        temp_engine.dispose()
        return True
        
    except Exception as e:
        logger.error(f"Error saat membuat database: {e}")
        return False

def setup_database():
    """Setup database connection dengan error handling"""
    # ✅ FIX: Check URL parsing dulu
    if not base_url or not db_name:
        logger.error("DATABASE_URL tidak valid! Check format di config.py")
        logger.error("Format yang benar: mysql://username:password@localhost:3306/database_name")
        return False
    
    try:
        # Step 1: Pastikan database exist
        if not create_database_if_not_exists():
            raise Exception("Gagal membuat database")
        
        # Step 2: Connect ke database yang sudah ada
        global engine, SessionLocal
        logger.info(f"Connecting to full database: {DATABASE_URL}")
        engine = create_engine(DATABASE_URL, echo=False)
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        
        # Step 3: Test connection
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("Koneksi database berhasil!")
        
        # Step 4: Create tables jika belum ada
        try:
            Base.metadata.create_all(bind=engine)
            logger.info("Tabel b    erhasil dibuat/diverifikasi!")
            return True
            
        except Exception as e:
            logger.error(f"Error saat membuat tabel: {e}")
            return False
            
    except OperationalError as e:
        logger.error(f"Database connection error: {e}")
        logger.error("Pastikan MySQL server berjalan dan kredensial di config.py benar!")
        return False
        
    except ProgrammingError as e:
        logger.error(f"Database programming error: {e}")
        return False
        
    except Exception as e:
        logger.error(f"Unexpected database error: {e}")
        return False

def get_database_status():
    """Check database status dan return info"""
    # ✅ FIX: Check URL parsing dulu
    if not base_url or not db_name:
        return {
            "mysql": "❌ Invalid DATABASE_URL format",
            "database": "❌ Cannot parse DATABASE_URL",
            "tables": "❌ URL error",
            "status": "error"
        }
    
    try:
        # Test basic connection
        temp_engine = create_engine(base_url)
        with temp_engine.connect():
            mysql_status = "✅ MySQL Server: Connected"
        temp_engine.dispose()
        
        # Test database existence
        try:
            engine = create_engine(DATABASE_URL)
            with engine.connect() as conn:
                result = conn.execute(text("SHOW TABLES"))
                tables = [row[0] for row in result.fetchall()]
                
            db_status = f"✅ Database '{db_name}': Connected"
            table_status = f"✅ Tables: {', '.join(tables) if tables else 'No tables'}"
            engine.dispose()
            
        except OperationalError:
            db_status = f"❌ Database '{db_name}': Not found"
            table_status = "❌ Tables: N/A"
            
        return {
            "mysql": mysql_status,
            "database": db_status, 
            "tables": table_status,
            "status": "ready" if "✅" in db_status else "error"
        }
        
    except Exception as e:
        return {
            "mysql": f"❌ MySQL Server: {str(e)}",
            "database": "❌ Database: Cannot connect",
            "tables": "❌ Tables: Cannot check", 
            "status": "error"
        }

# Initialize database saat import
engine = None
SessionLocal = None
database_ready = setup_database()

if not database_ready:
    logger.warning("Database setup gagal! Beberapa fungsi mungkin tidak bekerja.")

# ===== EMPLOYEE CRUD FUNCTIONS =====

# ✅ UPDATE: Helper functions untuk encoding conversion
def embedding_to_binary(embedding):
    """Convert embedding array to binary data"""
    if isinstance(embedding, list) and len(embedding) > 0:
        # DeepFace returns list with dict
        embedding_array = np.array(embedding[0]["embedding"], dtype=np.float32)
    elif isinstance(embedding, np.ndarray):
        embedding_array = embedding.astype(np.float32)
    else:
        embedding_array = np.array(embedding, dtype=np.float32)
    
    return embedding_array.tobytes()

def binary_to_embedding(binary_data):
    """Convert binary data back to embedding array"""
    if binary_data is None:
        return None
    return np.frombuffer(binary_data, dtype=np.float32)

def embedding_to_json(embedding):
    """Convert embedding to JSON string (alternative method)"""
    if isinstance(embedding, list) and len(embedding) > 0:
        embedding_array = np.array(embedding[0]["embedding"])
    elif isinstance(embedding, np.ndarray):
        embedding_array = embedding
    else:
        embedding_array = np.array(embedding)
    
    return json.dumps(embedding_array.tolist())

def json_to_embedding(json_str):
    """Convert JSON string back to embedding array"""
    if json_str is None:
        return None
    return np.array(json.loads(json_str))

def create_employee(name: str, face_embedding: str = None):
    """Create employee record"""
    if not database_ready:
        logger.error("Database tidak siap! Tidak bisa menambah employee.")
        return None
        
    db = SessionLocal()
    try:
        employee = Employee(name=name, face_embedding=face_embedding)
        db.add(employee)
        db.commit()
        db.refresh(employee)
        logger.info(f"Employee berhasil ditambahkan: {name} (ID: {employee.id})")
        return employee
        
    except Exception as e:
        db.rollback()
        logger.error(f"Error menambah employee: {e}")
        return None
        
    finally:
        db.close()

def get_employee_by_name(name: str):
    """Get employee by name"""
    if not database_ready:
        return None
        
    db = SessionLocal()
    try:
        employee = db.query(Employee).filter(Employee.name == name).first()
        return employee
        
    except Exception as e:
        logger.error(f"Error getting employee: {e}")
        return None
        
    finally:
        db.close()

def get_all_employees():
    """Get all employees with proper embedding handling"""
    if not database_ready:
        return []
    
    db = SessionLocal()
    try:
        employees = db.query(Employee).all()
        
        # Add property untuk check if has embedding
        for emp in employees:
            emp.has_face_embedding = emp.face_embedding is not None
            
        logger.info(f"Berhasil mengambil {len(employees)} employees")
        return employees
    except Exception as e:
        logger.error(f"Error getting employees: {e}")
        return []
    finally:
        db.close()

# ===== ATTENDANCE CRUD FUNCTIONS =====

def create_attendance(employee_id: int):
    """Create attendance record by employee_id"""
    if not database_ready:
        logger.error("Database tidak siap! Tidak bisa menambah attendance.")
        return None
        
    db = SessionLocal()
    try:
        # Check jika employee exist
        employee = db.query(Employee).filter(Employee.id == employee_id).first()
        if not employee:
            logger.error(f"Employee ID {employee_id} tidak ditemukan!")
            return None
        
        attendance = Attendance(employee_id=employee_id)
        db.add(attendance)
        db.commit()
        db.refresh(attendance)
        logger.info(f"Attendance berhasil ditambahkan untuk {employee.name} (ID: {employee_id})")
        return attendance
        
    except Exception as e:
        db.rollback()
        logger.error(f"Error menambah attendance: {e}")
        return None
        
    finally:
        db.close()

def create_attendance_by_name(name: str):
    """Create attendance record by employee name"""
    if not database_ready:
        return None
        
    # Cari employee berdasarkan nama
    employee = get_employee_by_name(name)
    if employee:
        return create_attendance(employee.id)
    else:
        logger.error(f"Employee dengan nama '{name}' tidak ditemukan!")
        return None

def get_attendance_today():
    """Get today's attendance dengan join ke employee"""
    if not database_ready:
        return []
        
    db = SessionLocal()
    try:
        from sqlalchemy.orm import joinedload
        from datetime import datetime, time
        
        # ✅ FIX: Gunakan date range + eager loading
        today = datetime.now().date()
        start_of_day = datetime.combine(today, time.min)  # 00:00:00
        end_of_day = datetime.combine(today, time.max)    # 23:59:59
        
        # Eager load employee relationship
        records = db.query(Attendance).options(
            joinedload(Attendance.employee)
        ).filter(
            Attendance.timestamp >= start_of_day,
            Attendance.timestamp <= end_of_day
        ).all()
        
        logger.info(f"Berhasil mengambil {len(records)} attendance hari ini")
        return records
        
    except Exception as e:
        logger.error(f"Error mengambil attendance: {e}")
        return []
        
    finally:
        db.close()

def get_all_attendance():
    """Get all attendance records dengan join ke employee"""
    if not database_ready:
        return []
        
    db = SessionLocal()
    try:
        from sqlalchemy.orm import joinedload
        
        # ✅ FIX: Eager load employee relationship
        records = db.query(Attendance).options(
            joinedload(Attendance.employee)
        ).order_by(Attendance.timestamp.desc()).all()
        
        logger.info(f"Berhasil mengambil {len(records)} total attendance")
        return records
        
    except Exception as e:
        logger.error(f"Error mengambil semua attendance: {e}")
        return []
        
    finally:
        db.close()

def check_attendance_exists_today(employee_name):
    """Check apakah employee sudah presensi hari ini"""
    if not database_ready:
        return False
        
    db = SessionLocal()
    try:
        from datetime import datetime, time
        from sqlalchemy.orm import joinedload
        
        today = datetime.now().date()
        start_of_day = datetime.combine(today, time.min)
        end_of_day = datetime.combine(today, time.max)
        
        # Check attendance dengan join ke employee
        existing_attendance = db.query(Attendance).join(Employee).filter(
            Employee.name == employee_name,
            Attendance.timestamp >= start_of_day,
            Attendance.timestamp <= end_of_day
        ).first()
        
        exists = existing_attendance is not None
        
        if exists:
            logger.info(f"Employee {employee_name} sudah presensi hari ini")
        else:
            logger.info(f"Employee {employee_name} belum presensi hari ini")
            
        return exists
        
    except Exception as e:
        logger.error(f"Error checking attendance for {employee_name}: {e}")
        return False
        
    finally:
        db.close()

def get_employee_last_attendance(employee_name):
    """Get last attendance dari employee"""
    if not database_ready:
        return None
        
    db = SessionLocal()
    try:
        from sqlalchemy.orm import joinedload
        
        last_attendance = db.query(Attendance).join(Employee).filter(
            Employee.name == employee_name
        ).order_by(Attendance.timestamp.desc()).first()
        
        return last_attendance
        
    except Exception as e:
        logger.error(f"Error getting last attendance for {employee_name}: {e}")
        return None
        
    finally:
        db.close()


# ===== UTILITY FUNCTIONS =====

def test_database_connection():
    """Test database connection dan return status"""
    try:
        if not database_ready:
            return False, "Database setup gagal"
            
        db = SessionLocal()
        try:
            # Test queries
            emp_count = db.query(Employee).count()
            att_count = db.query(Attendance).count()
            return True, f"Koneksi OK. Employees: {emp_count}, Attendance: {att_count}"
            
        finally:
            db.close()
            
    except Exception as e:
        return False, f"Error testing connection: {e}"

def get_database_info():
    """Get comprehensive database info untuk debugging"""
    info = get_database_status()
    info['ready'] = database_ready
    info['engine_url'] = DATABASE_URL if database_ready else "N/A"
    
    if database_ready:
        try:
            db = SessionLocal()
            emp_count = db.query(Employee).count()
            att_count = db.query(Attendance).count()
            info['employee_count'] = emp_count
            info['attendance_count'] = att_count
            db.close()
        except:
            info['employee_count'] = "Error getting count"
            info['attendance_count'] = "Error getting count"
    else:
        info['employee_count'] = "Database not ready"
        info['attendance_count'] = "Database not ready"
    
    return info

# ===== HELPER FUNCTIONS UNTUK HSE SYSTEM =====

def update_employee_face_embedding(employee_id, face_embedding):
    """Update face embedding for existing employee"""
    if not database_ready:
        return False
    
    db = SessionLocal()
    try:
        # Get employee
        employee = db.query(Employee).filter(Employee.id == employee_id).first()
        if not employee:
            logger.error(f"Employee with ID {employee_id} not found")
            return False
        
        # ✅ FIXED: Convert embedding to binary properly
        embedding_binary = embedding_to_binary(face_embedding)
        
        # Update face embedding
        employee.face_embedding = embedding_binary
        employee.updated_at = func.now()
        
        db.commit()
        logger.info(f"Updated face embedding for employee {employee.name} (ID: {employee_id})")
        return True
        
    except Exception as e:
        logger.error(f"Error updating face embedding for employee ID {employee_id}: {e}")
        db.rollback()
        return False
    finally:
        db.close()

def get_or_create_employee(name, face_embedding=None):
    """Get existing employee or create new one with face embedding"""
    if not database_ready:
        return None
    
    db = SessionLocal()
    try:
        # Check if employee exists
        employee = db.query(Employee).filter(Employee.name == name).first()
        
        if not employee:
            # Create new employee
            employee = Employee(name=name)
            
            # Add face embedding if provided
            if face_embedding:
                embedding_binary = embedding_to_binary(face_embedding)
                employee.face_embedding = embedding_binary
            
            db.add(employee)
            db.commit()
            db.refresh(employee)
            logger.info(f"Created new employee: {name} (ID: {employee.id})")
        else:
            # Update existing employee with face embedding if provided
            if face_embedding:
                embedding_binary = embedding_to_binary(face_embedding)
                employee.face_embedding = embedding_binary
                employee.updated_at = func.now()
                db.commit()
                logger.info(f"Updated face embedding for existing employee: {name} (ID: {employee.id})")
            else:
                logger.info(f"Found existing employee: {name} (ID: {employee.id})")
        
        return employee
        
    except Exception as e:
        logger.error(f"Error creating/getting employee {name}: {e}")
        db.rollback()
        return None
    finally:
        db.close()

def log_attendance_by_name(name: str):
    """Log attendance untuk employee (create employee jika belum ada)"""
    employee = get_or_create_employee(name)
    if employee:
        return create_attendance(employee.id)
    else:
        logger.error(f"Gagal membuat/mendapatkan employee: {name}")
        return None