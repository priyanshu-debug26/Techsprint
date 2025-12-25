from flask import Flask, render_template, request, jsonify, send_from_directory, make_response
import os, cv2, time, json, uuid, secrets
from deepface import DeepFace

app = Flask(__name__, template_folder='.', static_folder='.')

# Folders
DB_FOLDER = 'database'
PROCESSED_FOLDER = 'processed' 
HISTORY_FILE = 'attendance_history.json'

for folder in [DB_FOLDER, PROCESSED_FOLDER]:
    os.makedirs(folder, exist_ok=True)

# SHARED STATE
app_state = {
    "current_token": "INIT",
    "recent_scans": []
}

def get_all_students():
    students = []
    if os.path.exists(DB_FOLDER):
        for f in os.listdir(DB_FOLDER):
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                students.append(os.path.splitext(f)[0])
    return sorted(list(set(students)))

def load_history():
    if not os.path.exists(HISTORY_FILE): return []
    with open(HISTORY_FILE, 'r') as f: return json.load(f)

def save_to_history(entry):
    history = load_history()
    history.insert(0, entry)
    with open(HISTORY_FILE, 'w') as f: json.dump(history, f, indent=4)

# --- Routes ---

@app.route('/')
def index(): return render_template('index.html')

@app.route('/styles.css')
def serve_css():
    response = make_response(send_from_directory('.', 'styles.css'))
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    return response

@app.route('/<path:filename>')
def serve_static_files(filename):
    return send_from_directory('.', filename)

@app.route('/get_history')
def get_history_route():
    return jsonify(load_history())

@app.route('/get_db_students')
def get_db_students_route():
    return jsonify(get_all_students())

# --- QR LOGIC (RESIDENTIAL) ---

@app.route('/get_qr_token')
def get_qr_token():
    app_state['current_token'] = secrets.token_urlsafe(6).upper()
    return jsonify({"token": app_state['current_token']})

@app.route('/mark_qr_attendance', methods=['POST'])
def mark_qr_attendance():
    data = request.json
    token_received = data.get('token')
    
    if token_received != app_state['current_token']:
        return jsonify({"status": "error", "message": "Expired Token"}), 400

    student_name = "Harish" # Hardcoded for prototype
    
    entry = {
        "id": "QR-" + str(uuid.uuid4())[:6],
        "category": "Residential", # FIX: Added Category
        "time": time.strftime("%I:%M %p"),
        "date": time.strftime("%b %d"),
        "students": [student_name],
        "image_url": "https://cdn-icons-png.flaticon.com/512/3588/3588266.png"
    }
    save_to_history(entry)
    app_state['recent_scans'].append(student_name)
    
    return jsonify({"status": "success", "student": student_name})

@app.route('/warden_listen')
def warden_listen():
    if app_state['recent_scans']:
        scans = list(app_state['recent_scans'])
        app_state['recent_scans'] = [] 
        return jsonify({"new_scans": scans})
    return jsonify({"new_scans": []})

# --- FACE RECOGNITION (ACADEMIC) ---

@app.route('/upload_attendance', methods=['POST'])
def upload_attendance():
    if 'image' not in request.files: return jsonify({"error": "No image"}), 400
    file = request.files['image']
    session_id = str(uuid.uuid4())[:8]
    temp_path = f"temp_{session_id}.jpg"
    file.save(temp_path)

    try:
        img = cv2.imread(temp_path)
        if img is None: return jsonify({"error": "Invalid image"}), 400
        
        ratio = 640.0 / img.shape[1]
        dim = (640, int(img.shape[0] * ratio))
        img = cv2.resize(img, dim, interpolation=cv2.INTER_AREA)

        results = DeepFace.find(img_path=img, db_path=DB_FOLDER, model_name='ArcFace', 
                                detector_backend='retinaface', enforce_detection=False, align=True)

        recognized_names = []
        for df in results:
            if not df.empty:
                name = os.path.basename(df.iloc[0]['identity']).split('.')[0]
                recognized_names.append(name)
                x, y, w, h = int(df.iloc[0]['source_x']), int(df.iloc[0]['source_y']), int(df.iloc[0]['source_w']), int(df.iloc[0]['source_h'])
                cv2.rectangle(img, (x, y), (x + w, y + h), (99, 102, 241), 2)
                cv2.putText(img, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (99, 102, 241), 2)

        proc_filename = f"{session_id}.jpg"
        cv2.imwrite(os.path.join(PROCESSED_FOLDER, proc_filename), img, [cv2.IMWRITE_JPEG_QUALITY, 50])

        entry = {
            "id": session_id,
            "category": "Academic", # FIX: Added Category
            "time": time.strftime("%I:%M %p"),
            "date": time.strftime("%b %d"),
            "students": list(set(recognized_names)),
            "image_url": f"/processed/{proc_filename}"
        }
        save_to_history(entry)
        return jsonify(entry)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(temp_path): os.remove(temp_path)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)