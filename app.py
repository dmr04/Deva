
import os
import torch
from flask import Flask, request, send_from_directory, jsonify
from werkzeug.utils import secure_filename
from model import ActionRecognitionModel
from run_annotation import run_annotation
from action_templates import action_templates

app = Flask(__name__)
app.secret_key = "action_recognition_secret_key"
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max
app.config['ALLOWED_EXTENSIONS'] = {'mp4', 'avi', 'mov', 'mkv'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/')
def index():
    return send_from_directory('templates', 'index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'video' not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files['video']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        return jsonify({
            "filename": filename,
            "process_id": filename.split('.')[0]
        })

    return jsonify({"error": "File type not allowed"}), 400

@app.route('/process/<process_id>/<filename>')
def process_video(process_id, filename):
    try:
        input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        output_filename = f"annotated_{filename}"
        summary_filename = f"summary_{filename}.txt"
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
        summary_path = os.path.join(app.config['OUTPUT_FOLDER'], summary_filename)

        run_annotation(input_path, output_path, summary_path)

        summary = []
        if os.path.exists(summary_path):
            with open(summary_path, 'r') as f:
                summary = f.read().splitlines()

        return jsonify({
            "video_file": output_filename,
            "summary": summary
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/stream/<filename>')
def stream_video(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename)

@app.route('/download/<filename>')
def download_file(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True)
