import requests
import time
import sys
import json
from datetime import datetime

def check_health(url="http://localhost:5000"):
    """Check if the ML Trainer application is healthy"""
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            return True, "Application is running"
        else:
            return False, f"HTTP {response.status_code}"
    except requests.exceptions.ConnectionError:
        return False, "Connection refused"
    except requests.exceptions.Timeout:
        return False, "Request timeout"
    except Exception as e:
        return False, f"Error: {str(e)}"

def test_sample_workflow(base_url="http://localhost:5000"):
    """Test a complete workflow with sample data"""
    try:
        print("🧪 Testing sample workflow...")
        
        # Step 1: Load sample data
        print("  1. Loading sample data...")
        response = requests.post(
            f"{base_url}/upload_data",
            data={"sample_dataset": "diabetes"}
        )
        
        if response.status_code != 200:
            return False, f"Failed to load sample data: {response.status_code}"
        
        data = response.json()
        if not data.get("success"):
            return False, f"Sample data load failed: {data.get('message')}"
        
        columns = data.get("columns", [])
        if not columns:
            return False, "No columns found in sample data"
        
        # Step 2: Train models
        print("  2. Training models...")
        feature_columns = [col for col in columns if col != "target"]
        target_column = "target"
        
        train_response = requests.post(
            f"{base_url}/train_models",
            json={
                "features": feature_columns,
                "target": target_column
            }
        )
        
        if train_response.status_code != 200:
            return False, f"Failed to train models: {train_response.status_code}"
        
        train_data = train_response.json()
        if not train_data.get("success"):
            return False, f"Model training failed: {train_data.get('message')}"
        
        # Step 3: Make a prediction
        print("  3. Making prediction...")
        sample_input = {col: 0.1 for col in feature_columns}  # Simple test input
        
        predict_response = requests.post(
            f"{base_url}/predict",
            json={"input_data": sample_input}
        )
        
        if predict_response.status_code != 200:
            return False, f"Failed to make prediction: {predict_response.status_code}"
        
        predict_data = predict_response.json()
        if not predict_data.get("success"):
            return False, f"Prediction failed: {predict_data.get('message')}"
        
        return True, "Sample workflow completed successfully"
        
    except Exception as e:
        return False, f"Workflow test error: {str(e)}"

def monitor_application(url="http://localhost:5000", interval=30, duration=300):
    """Monitor application health for a specified duration"""
    print(f"📊 Monitoring application at {url}")
    print(f"   Interval: {interval}s, Duration: {duration}s")
    print("   Press Ctrl+C to stop\n")
    
    start_time = time.time()
    checks = 0
    successes = 0
    
    try:
        while time.time() - start_time < duration:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            is_healthy, message = check_health(url)
            
            checks += 1
            if is_healthy:
                successes += 1
                status = "✅ HEALTHY"
            else:
                status = "❌ UNHEALTHY"
            
            print(f"[{timestamp}] {status} - {message}")
            
            time.sleep(interval)
            
    except KeyboardInterrupt:
        print("\n⏹️  Monitoring stopped by user")
    
    uptime_percentage = (successes / checks * 100) if checks > 0 else 0
    print(f"\n📈 Summary:")
    print(f"   Total checks: {checks}")
    print(f"   Successful: {successes}")
    print(f"   Uptime: {uptime_percentage:.1f}%")

def main():
    if len(sys.argv) < 2:
        print("Usage: python health_check.py [command] [options]")
        print("\nCommands:")
        print("  check                    - Single health check")
        print("  test                     - Run sample workflow test")
        print("  monitor [interval] [duration] - Monitor health (default: 30s interval, 300s duration)")
        return
    
    command = sys.argv[1].lower()
    url = "http://localhost:5000"
    
    if command == "check":
        print("🏥 Checking application health...")
        is_healthy, message = check_health(url)
        
        if is_healthy:
            print(f"✅ {message}")
            sys.exit(0)
        else:
            print(f"❌ {message}")
            sys.exit(1)
    
    elif command == "test":
        print("🧪 Running workflow test...")
        success, message = test_sample_workflow(url)
        
        if success:
            print(f"✅ {message}")
            sys.exit(0)
        else:
            print(f"❌ {message}")
            sys.exit(1)
    
    elif command == "monitor":
        interval = int(sys.argv[2]) if len(sys.argv) > 2 else 30
        duration = int(sys.argv[3]) if len(sys.argv) > 3 else 300
        monitor_application(url, interval, duration)
    
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)

if __name__ == "__main__":
    main()
