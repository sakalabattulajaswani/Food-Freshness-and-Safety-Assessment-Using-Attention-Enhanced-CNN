import os
import warnings

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings("ignore")
#import os
import cv2
import numpy as np
import tensorflow as tf
import joblib
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import base64
from io import BytesIO
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif', 'webp'}

# Create uploads directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ==============================
# CONFIG
# ==============================
IMG_SIZE = 64
MODEL_PATH = "fruit_quality_attention_cnn.h5"
ENCODER_PATH = "label_encoder.pkl"
LAST_CONV_LAYER = "last_conv"

# ==============================
# Spatial Attention Layer
# ==============================
class SpatialAttention(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.conv = tf.keras.layers.Conv2D(
            filters=1,
            kernel_size=7,
            padding="same",
            activation="sigmoid"
        )

    def call(self, x):
        avg_pool = tf.reduce_mean(x, axis=-1, keepdims=True)
        max_pool = tf.reduce_max(x, axis=-1, keepdims=True)
        concat = tf.concat([avg_pool, max_pool], axis=-1)
        attention = self.conv(concat)
        return x * attention

    def get_config(self):
        return super().get_config()

# ==============================
# Load Model & Encoder
# ==============================
print("Loading model...")
model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={"SpatialAttention": SpatialAttention},
    compile=False
)
print("Model loaded successfully!")

print("Loading label encoder...")
label_encoder = joblib.load(ENCODER_PATH)
print("Label encoder loaded successfully!")

# ==============================
# Load CLIP Model (Zero-Shot)
# ==============================
print("Loading CLIP model...")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
print("CLIP model loaded successfully!")



def is_food_image(image_np):
    # Convert OpenCV → PIL
    image_rgb = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)

    labels = [
    "a photo of fresh food",
    "a photo of fruits and vegetables",
    "a photo of cooked food",
    "a non-food object like a car or person"
]

    inputs = clip_processor(
        text=labels,
        images=pil_image,
        return_tensors="pt",
        padding=True
    )

    outputs = clip_model(**inputs)
    probs = outputs.logits_per_image.softmax(dim=1).detach().numpy()[0]

    best_idx = np.argmax(probs)
    best_label = labels[best_idx]
    confidence = probs[best_idx]

    return best_label, confidence
    
# ==============================
# Grad-CAM Function
# ==============================
def grad_cam(img_array):
    grad_model = tf.keras.models.Model(
        model.inputs,
        [model.get_layer(LAST_CONV_LAYER).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_array)
        class_idx = tf.argmax(preds[0])
        loss = preds[:, class_idx]

    grads = tape.gradient(loss, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_out = conv_out[0]
    heatmap = tf.reduce_sum(conv_out * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-8

    return heatmap.numpy()

# ==============================
# Helper Functions
# ==============================
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def process_image(image):
    """Process image for prediction"""
    # Convert to RGB if needed
    if len(image.shape) == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    elif len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    # Resize and normalize
    img = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    img_norm = img / 255.0
    img_input = np.expand_dims(img_norm, axis=0)
    
    return img, img_norm, img_input

def image_to_base64(image):
    """Convert numpy array image to base64 string"""
    # Convert to uint8
    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8)
    
    # Convert BGR to RGB for PIL
    if len(image.shape) == 3:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image_rgb = image
    
    pil_image = Image.fromarray(image_rgb)
    buffered = BytesIO()
    pil_image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"

# ==============================
# Routes
# ==============================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict')
def predict_page():
    return render_template('predict.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/features')
def features():
    return render_template('features.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Please upload PNG, JPG, JPEG, GIF, or WEBP'}), 400
        
        # Read image
        file_bytes = file.read()
        nparr = np.frombuffer(file_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({'error': 'Could not decode image'}), 400
        
        # Store original for display
        original_image = image.copy()
        # ==============================
        # ZERO-SHOT VALIDATION (CLIP)
        # ==============================
        label, clip_conf = is_food_image(image)

        if "non-food" in label.lower() or clip_conf < 0.3:
            return jsonify({
                'success': False,
                'error': 'Invalid input. Please upload a food image.'
            }), 400
                # Process image for model
        img, img_norm, img_input = process_image(image)
        
        # Make prediction
        preds = model.predict(img_input, verbose=0)
        idx = np.argmax(preds)
        confidence = float(preds[0][idx])
        class_name = label_encoder.inverse_transform([idx])[0]
        
        # Parse class name
        if '__' in class_name:
            food_item, quality = class_name.split('__')
        elif '_' in class_name:
            parts = class_name.split('_')
            if len(parts) >= 2:
                food_item = parts[0]
                quality = parts[-1]
            else:
                food_item = class_name
                quality = "Unknown"
        else:
            food_item = class_name
            quality = "Unknown"
        
        # Generate Grad-CAM heatmap
        heatmap = grad_cam(img_input)
        heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        # Resize heatmap to match original image size for overlay
        original_height, original_width = original_image.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (original_width, original_height))
        
        # Resize processed image to original size for overlay
        img_resized = cv2.resize(img, (original_width, original_height))
        
        # Create overlay on original-sized image
        overlay = cv2.addWeighted(
            img_resized,
            0.6,
            heatmap_resized,
            0.4,
            0
        )
        
        # Convert to base64
        original_b64 = image_to_base64(original_image)
        overlay_b64 = image_to_base64(overlay)
        
        # Determine status
        is_fresh = "Healthy" in quality or "Fresh" in quality
        
        return jsonify({
            'success': True,
            'food_item': food_item,
            'quality': quality,
            'status': 'Fresh' if is_fresh else 'Rotten',
            'confidence': round(confidence * 100, 2),
            'original_image': original_b64,
            'heatmap_image': overlay_b64
        })
    
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

if __name__ == '__main__':
    import os
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'   # Hide TF warnings
    app.run(debug=False, host='0.0.0.0', port=5000)
