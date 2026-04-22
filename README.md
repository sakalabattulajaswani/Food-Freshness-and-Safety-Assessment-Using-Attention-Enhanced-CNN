# AI Freshness & Safety Assessment of Food Using Attention-Enhanced CNNs

A professional web application for real-time food freshness and safety assessment using advanced Attention-Enhanced Convolutional Neural Networks (CNNs) with Grad-CAM visualization.

## Features

- 🧠 **AI-Powered Analysis**: Advanced Attention-Enhanced CNN models for accurate food quality assessment
- ⚡ **Real-Time Processing**: Instant predictions with visual heatmaps
- 🛡️ **Safety First**: Detect freshness and safety issues before consumption
- 📊 **High Accuracy**: State-of-the-art deep learning with Grad-CAM visualization
- 📱 **Responsive Design**: Works seamlessly on desktop, tablet, and mobile devices
- 🎨 **Modern UI**: Beautiful, intuitive interface with stunning visuals

## Supported Food Items

### Fruits
- Apple, Banana, Mango, Orange, Grape, Strawberry, Guava, Jujube, Pomegranate

### Vegetables
- Bell Pepper, Carrot, Cucumber, Potato, Tomato

### Other
- Bread, Dairy Products, Meat

## Installation

1. **Clone or navigate to the project directory**

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure model files are present**
   - `fruit_quality_attention_cnn.h5` - The trained model
   - `label_encoder.pkl` - Label encoder for class names

## Running the Application

1. **Start the Flask server**
   ```bash
   python app.py
   ```

2. **Open your browser**
   - Navigate to `http://localhost:5000` or `http://127.0.0.1:5000`

3. **Use the application**
   - Go to the **Predict** page
   - Upload an image of food
   - Get instant freshness assessment with AI heatmap visualization

## Project Structure

```
.
├── app.py                      # Flask application
├── requirements.txt            # Python dependencies
├── fruit_quality_attention_cnn.h5  # Trained model
├── label_encoder.pkl           # Label encoder
├── templates/                  # HTML templates
│   ├── base.html              # Base template
│   ├── index.html             # Landing page
│   ├── predict.html           # Prediction page
│   ├── about.html             # About page
│   ├── features.html          # Features page
│   └── contact.html           # Contact page
├── static/
│   ├── css/
│   │   └── style.css          # Main stylesheet
│   ├── js/
│   │   └── main.js            # JavaScript functionality
│   └── images/                # Image assets
└── uploads/                    # Uploaded images (auto-created)
```

## Technology Stack

- **Backend**: Flask (Python)
- **AI/ML**: TensorFlow/Keras
- **Image Processing**: OpenCV
- **Visualization**: Grad-CAM
- **Frontend**: HTML5, CSS3, JavaScript
- **Styling**: Custom CSS with modern design

## Model Information

- **Architecture**: Attention-Enhanced CNN with Spatial Attention
- **Training Data**: 31,889 images across 34 food categories
- **Input Size**: 64x64 pixels
- **Output**: 34 classes (various foods in Healthy/Rotten states)

## API Endpoints

- `GET /` - Landing page
- `GET /predict` - Prediction page
- `GET /about` - About page
- `GET /features` - Features page
- `GET /contact` - Contact page
- `POST /api/predict` - Prediction API endpoint

## Usage Tips

- Use good lighting when taking photos
- Capture the entire food item clearly
- Avoid blurry or dark images
- Ensure the food item is in focus

## License

This project is for academic/research purposes.

## Contact

For questions or support, please visit the Contact page in the application.

---

**Note**: Make sure you have the model files (`fruit_quality_attention_cnn.h5` and `label_encoder.pkl`) in the project root directory before running the application.

