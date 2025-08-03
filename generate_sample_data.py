import pandas as pd
import numpy as np
from sklearn.datasets import make_regression, load_diabetes, make_classification
import os

def generate_sample_datasets():
    """Generate and save sample datasets for testing"""
    
    # Create sample_data directory
    os.makedirs('sample_data', exist_ok=True)
    
    # 1. House Price Prediction Dataset
    np.random.seed(42)
    n_samples = 1000
    
    # Generate features
    bedrooms = np.random.randint(1, 6, n_samples)
    bathrooms = np.random.randint(1, 4, n_samples)
    sqft = np.random.normal(2000, 500, n_samples)
    sqft = np.clip(sqft, 500, 5000)
    age = np.random.randint(0, 50, n_samples)
    garage = np.random.randint(0, 4, n_samples)
    
    # Generate price based on features with some noise
    price = (
        bedrooms * 15000 +
        bathrooms * 10000 +
        sqft * 150 +
        garage * 8000 -
        age * 500 +
        np.random.normal(0, 20000, n_samples)
    )
    price = np.clip(price, 50000, 800000)
    
    house_data = pd.DataFrame({
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'sqft_living': sqft,
        'age_years': age,
        'garage_spaces': garage,
        'price': price
    })
    
    house_data.to_csv('sample_data/house_prices.csv', index=False)
    print("Generated house_prices.csv")
    
    # 2. Sales Prediction Dataset
    np.random.seed(123)
    n_samples = 800
    
    advertising_spend = np.random.normal(50000, 15000, n_samples)
    advertising_spend = np.clip(advertising_spend, 10000, 100000)
    
    market_size = np.random.normal(1000000, 200000, n_samples)
    market_size = np.clip(market_size, 500000, 2000000)
    
    competition = np.random.randint(1, 10, n_samples)
    season = np.random.choice(['Spring', 'Summer', 'Fall', 'Winter'], n_samples)
    
    # Convert season to numeric
    season_numeric = {'Spring': 1, 'Summer': 2, 'Fall': 3, 'Winter': 4}
    season_num = [season_numeric[s] for s in season]
    
    # Generate sales based on features
    sales = (
        advertising_spend * 0.8 +
        market_size * 0.05 +
        (10 - competition) * 5000 +
        np.array(season_num) * 2000 +
        np.random.normal(0, 10000, n_samples)
    )
    sales = np.clip(sales, 10000, 200000)
    
    sales_data = pd.DataFrame({
        'advertising_spend': advertising_spend,
        'market_size': market_size,
        'competition_level': competition,
        'season_numeric': season_num,
        'sales': sales
    })
    
    sales_data.to_csv('sample_data/sales_prediction.csv', index=False)
    print("Generated sales_prediction.csv")
    
    # 3. Student Performance Dataset
    np.random.seed(456)
    n_samples = 1200
    
    study_hours = np.random.normal(25, 8, n_samples)
    study_hours = np.clip(study_hours, 5, 50)
    
    attendance = np.random.normal(85, 10, n_samples)
    attendance = np.clip(attendance, 50, 100)
    
    previous_grade = np.random.normal(75, 12, n_samples)
    previous_grade = np.clip(previous_grade, 40, 100)
    
    sleep_hours = np.random.normal(7, 1.5, n_samples)
    sleep_hours = np.clip(sleep_hours, 4, 10)
    
    extracurricular = np.random.randint(0, 6, n_samples)
    
    # Generate final grade
    final_grade = (
        study_hours * 1.2 +
        attendance * 0.3 +
        previous_grade * 0.4 +
        sleep_hours * 2 +
        extracurricular * 1.5 +
        np.random.normal(0, 5, n_samples)
    )
    final_grade = np.clip(final_grade, 0, 100)
    
    student_data = pd.DataFrame({
        'study_hours_per_week': study_hours,
        'attendance_percentage': attendance,
        'previous_grade': previous_grade,
        'sleep_hours_per_night': sleep_hours,
        'extracurricular_activities': extracurricular,
        'final_grade': final_grade
    })
    
    student_data.to_csv('sample_data/student_performance.csv', index=False)
    print("Generated student_performance.csv")
    
    # 4. Energy Consumption Dataset
    np.random.seed(789)
    n_samples = 1500
    
    temperature = np.random.normal(20, 10, n_samples)
    humidity = np.random.normal(50, 15, n_samples)
    humidity = np.clip(humidity, 20, 80)
    
    occupancy = np.random.randint(1, 50, n_samples)
    building_age = np.random.randint(1, 30, n_samples)
    floor_area = np.random.normal(1000, 300, n_samples)
    floor_area = np.clip(floor_area, 300, 2000)
    
    # Generate energy consumption
    energy = (
        abs(temperature - 22) * 10 +  # More energy needed when temp deviates from 22°C
        humidity * 0.5 +
        occupancy * 15 +
        building_age * 2 +
        floor_area * 0.1 +
        np.random.normal(0, 50, n_samples)
    )
    energy = np.clip(energy, 100, 2000)
    
    energy_data = pd.DataFrame({
        'temperature_celsius': temperature,
        'humidity_percentage': humidity,
        'occupancy_count': occupancy,
        'building_age_years': building_age,
        'floor_area_sqm': floor_area,
        'energy_consumption_kwh': energy
    })
    
    energy_data.to_csv('sample_data/energy_consumption.csv', index=False)
    print("Generated energy_consumption.csv")
    
    print("\nAll sample datasets generated successfully!")
    print("\nDataset summaries:")
    
    datasets = [
        ('house_prices.csv', house_data),
        ('sales_prediction.csv', sales_data),
        ('student_performance.csv', student_data),
        ('energy_consumption.csv', energy_data)
    ]
    
    for name, data in datasets:
        print(f"\n{name}:")
        print(f"  Shape: {data.shape}")
        print(f"  Columns: {list(data.columns)}")
        print(f"  Target: {data.columns[-1]}")

if __name__ == "__main__":
    generate_sample_datasets()
