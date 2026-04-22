# Quick Start Guide

## Prerequisites
- Python 3.8 or higher
- Model files: `fruit_quality_attention_cnn.h5` and `label_encoder.pkl` in the project root

## Installation Steps

1. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the application**
   ```bash
   python app.py
   ```

3. **Access the application**
   - Open your browser
   - Go to: `http://localhost:5000`

## Using the Application

1. **Home Page**: Beautiful landing page with project overview
2. **Predict Page**: Upload food images for freshness assessment
3. **Features Page**: Learn about the AI technology
4. **About Page**: Project information and statistics
5. **Contact Page**: Get in touch

## Testing the Prediction

1. Navigate to the **Predict** page
2. Click "Choose File" or drag and drop an image
3. Wait for AI analysis (usually 2-5 seconds)
4. View results:
   - Original image
   - AI heatmap visualization (Grad-CAM)
   - Food item name
   - Freshness status (Fresh/Rotten)
   - Confidence score

## Troubleshooting

**Model not found error:**
- Ensure `fruit_quality_attention_cnn.h5` and `label_encoder.pkl` are in the project root directory

**Port already in use:**
- Change the port in `app.py`: `app.run(debug=True, host='0.0.0.0', port=5001)`

**Import errors:**
- Make sure all dependencies are installed: `pip install -r requirements.txt`

**Image upload fails:**
- Check file size (max 16MB)
- Ensure file format is supported (PNG, JPG, JPEG, GIF, WEBP)

