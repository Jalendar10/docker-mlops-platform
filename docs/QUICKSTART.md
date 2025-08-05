# 🚀 Quick Start Guide

## Fastest Way to Get Started

### Using Docker (Recommended)

1. **Run the setup script:**
   ```bash
   # On macOS/Linux
   ./setup.sh
   
   # On Windows
   setup.bat
   ```

2. **Open your browser:**
   ```
   http://localhost:5000
   ```

3. **Start training models:**
   - Upload a CSV file or use sample data
   - Select features and target
   - Train models and compare results!

### Manual Docker Setup

```bash
# Build and run
docker-compose up --build

# Or without compose
docker build -t ml-trainer .
docker run -p 5000:5000 ml-trainer
```

### Local Python Setup

```bash
pip install -r requirements.txt
python app.py
```

## 🎯 5-Minute Demo

1. **Load Sample Data**: Choose "Diabetes Dataset" from dropdown
2. **Select Features**: Check all boxes except "target"
3. **Set Target**: Select "target" from dropdown
4. **Train Models**: Click "Train Models" button
5. **View Results**: See model comparison table and charts
6. **Make Prediction**: Enter values and click "Predict"
7. **Export Model**: Download your trained model package

## 📊 Sample Datasets Included

- **Diabetes Dataset**: Medical progression prediction
- **House Prices**: Real estate value prediction
- **Sales Prediction**: Business forecasting
- **Student Performance**: Academic grade prediction
- **Energy Consumption**: Building efficiency analysis

## 🛠 Troubleshooting

### Port 5000 in Use?
```bash
# Use different port
docker run -p 8080:5000 ml-trainer
# Then visit: http://localhost:8080
```

### Need Help?
```bash
# Check application health
python health_check.py check

# Run workflow test
python health_check.py test

# Monitor application
python health_check.py monitor
```

## 🏃‍♂️ Next Steps

1. **Upload your own data** - Any CSV file with numeric columns
2. **Experiment with features** - Try different combinations
3. **Export your best model** - Share with your team
4. **Deploy to production** - Use the Docker container

---

**That's it! You're ready to build ML models!** 🤖✨
