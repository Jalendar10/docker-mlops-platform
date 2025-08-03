"""
ML Model Trainer - Advanced MLOps Platform
Developed by JALENDAR REDDY
© 2025 JALENDAR REDDY - All Rights Reserved
"""

import pandas as pd
import numpy as np
from sklearn.datasets import (
    # Toy datasets
    load_iris, load_diabetes, load_digits, load_linnerud, load_wine, load_breast_cancer,
    # Real world datasets
    fetch_olivetti_faces, fetch_20newsgroups, fetch_lfw_people, fetch_covtype, 
    fetch_rcv1, fetch_kddcup99, fetch_california_housing, fetch_species_distributions,
    # Generated datasets
    make_regression, make_classification, make_blobs, make_circles, make_moons,
    make_swiss_roll, make_s_curve, make_sparse_coded_signal, make_low_rank_matrix,
    make_sparse_spd_matrix, make_gaussian_quantiles, make_hastie_10_2,
    make_multilabel_classification, make_biclusters, make_checkerboard
)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVR, SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    accuracy_score, precision_score, recall_score, f1_score, classification_report
)
import joblib
import os
import json
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
import uuid
import logging
import zipfile
import shutil


class MLModelTrainer:
    def __init__(self):
        """Initialize ML Model Trainer - Developed by JALENDAR REDDY"""
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_columns = []
        self.target_column = None
        self.best_model = None
        self.best_model_name = None
        self.problem_type = None  # 'regression' or 'classification'
        
        # Unique ID-based tracking system
        self.current_run_id = None
        self.training_runs = {}  # {run_id: {results, metadata, logs}}
        self.training_logs = []  # Real-time logs
        
        # Setup logging
        self.logger = logging.getLogger(f"MLTrainer_{id(self)}")
        self.logger.setLevel(logging.INFO)
        
        # Enhanced model collections
        self.regression_models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=1.0),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'Support Vector Regression': SVR(kernel='rbf'),
            'K-Neighbors Regressor': KNeighborsRegressor(n_neighbors=5),
            'Decision Tree': DecisionTreeRegressor(random_state=42)
        }
        
        self.classification_models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'Support Vector Machine': SVC(kernel='rbf', random_state=42),
            'Naive Bayes': GaussianNB(),
            'K-Neighbors': KNeighborsClassifier(n_neighbors=5),
            'Decision Tree': DecisionTreeClassifier(random_state=42)
        }
        
        self.trained_models = {}
        self.results = {}  # Legacy support
        
    def log_message(self, message, level="INFO"):
        """Add a message to training logs"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = {
            'timestamp': timestamp,
            'level': level,
            'message': message
        }
        self.training_logs.append(log_entry)
        # Also print to console in readable format
        print(f"[{timestamp}] {level}: {message}")
        
    def get_training_logs(self):
        """Get all training logs"""
        return self.training_logs
    
    def get_training_logs_text(self):
        """Get all training logs as formatted text strings"""
        return [f"[{log['timestamp']}] {log['level']}: {log['message']}" for log in self.training_logs]
        
    def clear_logs(self):
        """Clear training logs"""
        self.training_logs = []
        
    def load_sample_data(self, dataset_name='diabetes'):
        """Load sample datasets from sklearn - Enhanced by JALENDAR REDDY"""
        
        # Toy datasets
        if dataset_name == 'iris':
            data = load_iris()
            df = pd.DataFrame(data.data, columns=data.feature_names)
            df['target'] = data.target
            df['target_name'] = [data.target_names[i] for i in data.target]
            return df
            
        elif dataset_name == 'diabetes':
            data = load_diabetes()
            df = pd.DataFrame(data.data, columns=data.feature_names)
            df['target'] = data.target
            return df
            
        elif dataset_name == 'digits':
            data = load_digits()
            # For digits, we'll use a subset of features for visualization
            df = pd.DataFrame(data.data)
            df.columns = [f'pixel_{i}' for i in range(data.data.shape[1])]
            df['target'] = data.target
            return df
            
        elif dataset_name == 'linnerud':
            data = load_linnerud()
            df = pd.DataFrame(data.data, columns=data.feature_names)
            # For linnerud, we'll use the first target
            df['target'] = data.target[:, 0]
            return df
            
        elif dataset_name == 'wine':
            data = load_wine()
            df = pd.DataFrame(data.data, columns=data.feature_names)
            df['target'] = data.target
            df['target_name'] = [data.target_names[i] for i in data.target]
            return df
            
        elif dataset_name == 'breast_cancer':
            data = load_breast_cancer()
            df = pd.DataFrame(data.data, columns=data.feature_names)
            df['target'] = data.target
            df['target_name'] = [data.target_names[i] for i in data.target]
            return df
            
        # Real world datasets
        elif dataset_name == 'california_housing':
            data = fetch_california_housing()
            df = pd.DataFrame(data.data, columns=data.feature_names)
            df['target'] = data.target
            return df
            
        elif dataset_name == 'olivetti_faces':
            data = fetch_olivetti_faces()
            # For faces, we'll use a subset of features
            df = pd.DataFrame(data.data)
            df.columns = [f'pixel_{i}' for i in range(data.data.shape[1])]
            df['target'] = data.target
            return df
            
        elif dataset_name == 'covtype':
            data = fetch_covtype()
            # Use a subset for faster processing
            subset_size = min(5000, data.data.shape[0])
            indices = np.random.choice(data.data.shape[0], subset_size, replace=False)
            df = pd.DataFrame(data.data[indices])
            df.columns = [f'feature_{i}' for i in range(data.data.shape[1])]
            df['target'] = data.target[indices]
            return df
            
        # Generated datasets
        elif dataset_name == 'regression_sample':
            X, y = make_regression(n_samples=1000, n_features=10, noise=0.1, random_state=42)
            feature_names = [f'feature_{i}' for i in range(X.shape[1])]
            df = pd.DataFrame(X, columns=feature_names)
            df['target'] = y
            return df
            
        elif dataset_name == 'classification_sample':
            X, y = make_classification(n_samples=1000, n_features=10, n_classes=3, 
                                     n_redundant=0, random_state=42)
            feature_names = [f'feature_{i}' for i in range(X.shape[1])]
            df = pd.DataFrame(X, columns=feature_names)
            df['target'] = y
            return df
            
        elif dataset_name == 'blobs':
            X, y = make_blobs(n_samples=1000, centers=3, random_state=42)
            df = pd.DataFrame(X, columns=['feature_0', 'feature_1'])
            df['target'] = y
            return df
            
        elif dataset_name == 'circles':
            X, y = make_circles(n_samples=1000, noise=0.1, random_state=42)
            df = pd.DataFrame(X, columns=['feature_0', 'feature_1'])
            df['target'] = y
            return df
            
        elif dataset_name == 'moons':
            X, y = make_moons(n_samples=1000, noise=0.1, random_state=42)
            df = pd.DataFrame(X, columns=['feature_0', 'feature_1'])
            df['target'] = y
            return df
            
        elif dataset_name == 'swiss_roll':
            X, color = make_swiss_roll(n_samples=1000, random_state=42)
            df = pd.DataFrame(X, columns=['feature_0', 'feature_1', 'feature_2'])
            df['target'] = color
            return df
            
        elif dataset_name == 'gaussian_quantiles':
            X, y = make_gaussian_quantiles(n_samples=1000, n_features=5, 
                                         n_classes=3, random_state=42)
            feature_names = [f'feature_{i}' for i in range(X.shape[1])]
            df = pd.DataFrame(X, columns=feature_names)
            df['target'] = y
            return df
            
        else:
            raise ValueError(f"Unknown dataset name: {dataset_name}")
    
    def get_available_datasets(self):
        """Get list of all available datasets - By JALENDAR REDDY"""
        return {
            'Toy Datasets': [
                'iris', 'diabetes', 'digits', 'linnerud', 'wine', 'breast_cancer'
            ],
            'Real World Datasets': [
                'california_housing', 'olivetti_faces', 'covtype'
            ],
            'Generated Datasets': [
                'regression_sample', 'classification_sample', 'blobs', 
                'circles', 'moons', 'swiss_roll', 'gaussian_quantiles'
            ]
        }
    
    def load_data(self, file_path=None, dataset_name=None):
        """Load data from file or sample dataset"""
        if file_path:
            if file_path.endswith('.csv'):
                return pd.read_csv(file_path)
            else:
                raise ValueError("Only CSV files are supported")
        elif dataset_name:
            return self.load_sample_data(dataset_name)
        else:
            raise ValueError("Either file_path or dataset_name must be provided")
    
    def prepare_data(self, data, feature_columns=None, target_column=None, test_size=0.2, auto_detect=True):
        """Prepare data for training with automatic data type detection - Enhanced by JALENDAR REDDY"""
        self.log_message("🔄 Starting advanced data preparation...")
        
        try:
            self.data = data.copy()  # Make a copy to avoid modifying original
            
            # Auto-detect target column if not provided
            if target_column is None and auto_detect:
                target_column = self._auto_detect_target_column(data)
                self.log_message(f"🎯 Auto-detected target column: {target_column}")
            
            # Auto-detect feature columns if not provided
            if feature_columns is None and auto_detect:
                feature_columns = [col for col in data.columns if col != target_column]
                self.log_message(f"🔍 Auto-detected {len(feature_columns)} feature columns")
            
            self.feature_columns = feature_columns
            self.target_column = target_column
            
            self.log_message(f"📊 Dataset shape: {data.shape}")
            self.log_message(f"🎯 Features: {len(feature_columns)} columns")
            self.log_message(f"🎯 Target: {target_column}")
            
            # Analyze data types
            self._analyze_data_types(data)
            
            # Prepare features and target
            X = data[feature_columns].copy()
            y = data[target_column].copy()
            
            # Detect problem type with enhanced logic
            self.problem_type = self._detect_problem_type(y)
            self.log_message(f"🤖 Problem type detected: {self.problem_type}")
            
            # Handle missing values
            X = self._handle_missing_values(X)
            y = self._handle_target_missing_values(y)
            
            # Preprocess features based on data types
            X_processed = self._preprocess_features(X)
            
            # Preprocess target if needed
            y_processed = self._preprocess_target(y)
            
            # Split data
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X_processed, y_processed, test_size=test_size, random_state=42, 
                stratify=y_processed if self.problem_type == 'classification' and len(np.unique(y_processed)) > 1 else None
            )
            
            self.log_message(f"✅ Data split completed with stratification")
            self.log_message(f"📊 Training set: {self.X_train.shape[0]} samples")
            self.log_message(f"📊 Test set: {self.X_test.shape[0]} samples")
            
            # Store preprocessing info
            self._store_preprocessing_info(X, y)
            
        except Exception as e:
            self.log_message(f"❌ Error in data preparation: {str(e)}", "ERROR")
            raise e
    
    def _auto_detect_target_column(self, data):
        """Auto-detect the target column based on naming conventions and data patterns"""
        # Common target column names
        target_candidates = ['target', 'label', 'class', 'y', 'output', 'result', 'price', 'value']
        
        # Check for exact matches first
        for candidate in target_candidates:
            if candidate.lower() in [col.lower() for col in data.columns]:
                return [col for col in data.columns if col.lower() == candidate.lower()][0]
        
        # Check for partial matches
        for candidate in target_candidates:
            for col in data.columns:
                if candidate.lower() in col.lower():
                    return col
        
        # If no match found, assume last column is target
        return data.columns[-1]
    
    def _analyze_data_types(self, data):
        """Analyze and log data types for better understanding"""
        self.log_message("🔍 Analyzing data types...")
        
        # Numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        self.log_message(f"📊 Numeric columns ({len(numeric_cols)}): {numeric_cols[:5]}{'...' if len(numeric_cols) > 5 else ''}")
        
        # Categorical columns
        categorical_cols = data.select_dtypes(include=['object', 'category']).columns.tolist()
        self.log_message(f"📝 Categorical columns ({len(categorical_cols)}): {categorical_cols[:5]}{'...' if len(categorical_cols) > 5 else ''}")
        
        # Boolean columns
        boolean_cols = data.select_dtypes(include=['bool']).columns.tolist()
        if boolean_cols:
            self.log_message(f"✅ Boolean columns ({len(boolean_cols)}): {boolean_cols}")
        
        # Check for missing values
        missing_info = data.isnull().sum()
        missing_cols = missing_info[missing_info > 0]
        if len(missing_cols) > 0:
            self.log_message(f"⚠️ Columns with missing values: {dict(missing_cols)}")
        else:
            self.log_message("✅ No missing values detected")
    
    def _detect_problem_type(self, y):
        """Enhanced problem type detection"""
        unique_values = len(np.unique(y))
        total_samples = len(y)
        
        # Check data type
        is_numeric = pd.api.types.is_numeric_dtype(y)
        is_categorical = pd.api.types.is_categorical_dtype(y) or pd.api.types.is_object_dtype(y)
        
        # Ratio of unique values to total samples
        unique_ratio = unique_values / total_samples
        
        self.log_message(f"📈 Target analysis - Unique values: {unique_values}, Total samples: {total_samples}")
        self.log_message(f"📈 Unique ratio: {unique_ratio:.4f}, Is numeric: {is_numeric}, Is categorical: {is_categorical}")
        
        # Classification criteria
        if (unique_values <= 20 and unique_ratio < 0.05) or is_categorical or y.dtype == 'bool':
            return 'classification'
        elif is_numeric and (unique_values > 20 or unique_ratio > 0.05):
            return 'regression'
        else:
            # Default to classification for ambiguous cases
            self.log_message("⚠️ Ambiguous target type, defaulting to classification")
            return 'classification'
    
    def _handle_missing_values(self, X):
        """Handle missing values in features"""
        if X.isnull().sum().sum() > 0:
            self.log_message("🔧 Handling missing values in features...")
            
            # Separate numeric and categorical columns
            numeric_cols = X.select_dtypes(include=[np.number]).columns
            categorical_cols = X.select_dtypes(include=['object', 'category']).columns
            
            X_processed = X.copy()
            
            # Fill numeric missing values with median
            if len(numeric_cols) > 0:
                X_processed[numeric_cols] = X_processed[numeric_cols].fillna(X_processed[numeric_cols].median())
                self.log_message(f"🔢 Filled numeric missing values with median for {len(numeric_cols)} columns")
            
            # Fill categorical missing values with mode
            if len(categorical_cols) > 0:
                for col in categorical_cols:
                    mode_value = X_processed[col].mode()
                    if len(mode_value) > 0:
                        X_processed[col] = X_processed[col].fillna(mode_value[0])
                    else:
                        X_processed[col] = X_processed[col].fillna('Unknown')
                self.log_message(f"📝 Filled categorical missing values with mode for {len(categorical_cols)} columns")
            
            return X_processed
        else:
            self.log_message("✅ No missing values in features")
            return X
    
    def _handle_target_missing_values(self, y):
        """Handle missing values in target"""
        if y.isnull().sum() > 0:
            self.log_message(f"⚠️ Found {y.isnull().sum()} missing values in target, removing rows...")
            return y.dropna()
        else:
            self.log_message("✅ No missing values in target")
            return y
    
    def _preprocess_features(self, X):
        """Preprocess features based on their data types"""
        self.log_message("🔧 Preprocessing features...")
        
        # Separate numeric and categorical columns
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        
        X_processed = X.copy()
        
        # Handle categorical variables
        if len(categorical_cols) > 0:
            self.log_message(f"� Encoding {len(categorical_cols)} categorical columns...")
            
            for col in categorical_cols:
                unique_values = X_processed[col].nunique()
                
                if unique_values <= 10:  # One-hot encode for low cardinality
                    dummies = pd.get_dummies(X_processed[col], prefix=col, drop_first=True)
                    X_processed = X_processed.drop(col, axis=1)
                    X_processed = pd.concat([X_processed, dummies], axis=1)
                    self.log_message(f"   📊 One-hot encoded '{col}' ({unique_values} categories)")
                else:  # Label encode for high cardinality
                    le = LabelEncoder()
                    X_processed[col] = le.fit_transform(X_processed[col].astype(str))
                    self.log_message(f"   🏷️ Label encoded '{col}' ({unique_values} categories)")
        
        # Convert boolean columns to numeric
        bool_cols = X_processed.select_dtypes(include=['bool']).columns
        if len(bool_cols) > 0:
            X_processed[bool_cols] = X_processed[bool_cols].astype(int)
            self.log_message(f"✅ Converted {len(bool_cols)} boolean columns to numeric")
        
        # Ensure all columns are numeric
        X_processed = X_processed.select_dtypes(include=[np.number])
        
        self.log_message(f"✅ Feature preprocessing completed. Final shape: {X_processed.shape}")
        return X_processed
    
    def _preprocess_target(self, y):
        """Preprocess target variable"""
        if self.problem_type == 'classification' and not pd.api.types.is_numeric_dtype(y):
            self.log_message("🔤 Encoding categorical target...")
            le = LabelEncoder()
            y_encoded = le.fit_transform(y.astype(str))
            self.target_encoder = le  # Store for later use
            self.log_message(f"✅ Target encoded with {len(le.classes_)} classes: {le.classes_[:5]}{'...' if len(le.classes_) > 5 else ''}")
            return y_encoded
        else:
            self.target_encoder = None
            return y
    
    def _store_preprocessing_info(self, X, y):
        """Store preprocessing information for later use"""
        self.preprocessing_info = {
            'original_feature_types': X.dtypes.to_dict(),
            'original_target_type': y.dtype,
            'numeric_features': X.select_dtypes(include=[np.number]).columns.tolist(),
            'categorical_features': X.select_dtypes(include=['object', 'category']).columns.tolist(),
            'final_feature_count': self.X_train.shape[1],
            'target_encoder': getattr(self, 'target_encoder', None)
        }
        
        self.log_message(f"💾 Preprocessing info stored: {self.preprocessing_info['final_feature_count']} final features")
        
    def _find_best_model(self):
        """Find the best performing model - By JALENDAR REDDY"""
        if not self.results:
            return
        
        best_score = -np.inf
        best_name = None
        
        metric_key = 'r2_score' if self.problem_type == 'regression' else 'accuracy'
        
        for name, metrics in self.results.items():
            if 'error' not in metrics:
                score = metrics.get(metric_key, -np.inf)
                if score > best_score:
                    best_score = score
                    best_name = name
        
        if best_name:
            self.best_model = self.trained_models[best_name]
            self.best_model_name = best_name
            print(f"🏆 Best model: {best_name} ({metric_key}: {best_score:.4f})")
    
    def get_results_summary(self):
        """Get formatted results summary - By JALENDAR REDDY"""
        summary = []
        
        for name, metrics in self.results.items():
            if 'error' in metrics:
                summary.append({
                    'model': name,
                    'status': 'Error',
                    'error': metrics['error']
                })
            else:
                if self.problem_type == 'regression':
                    summary.append({
                        'model': name,
                        'r2_score': round(metrics['r2_score'], 4),
                        'rmse': round(metrics['rmse'], 4),
                        'mae': round(metrics['mae'], 4),
                        'is_best': name == self.best_model_name
                    })
                else:
                    summary.append({
                        'model': name,
                        'accuracy': round(metrics['accuracy'], 4),
                        'precision': round(metrics['precision'], 4),
                        'recall': round(metrics['recall'], 4),
                        'f1_score': round(metrics['f1_score'], 4),
                        'is_best': name == self.best_model_name
                    })
        
        return summary
    
    def train_all_models(self):
        """Train all models with unique ID tracking and comprehensive logging"""
        if self.X_train is None:
            error_msg = "Data not prepared. Call prepare_data first."
            self.log_message(f"❌ {error_msg}", "ERROR")
            raise ValueError(error_msg)
        
        # Generate unique run ID
        self.current_run_id = str(uuid.uuid4())[:8]
        self.log_message(f"🚀 Starting training run: {self.current_run_id}")
        
        # Initialize run tracking
        run_data = {
            'id': self.current_run_id,
            'timestamp': datetime.now().isoformat(),
            'problem_type': self.problem_type,
            'dataset_shape': self.data.shape,
            'features': self.feature_columns,
            'target': self.target_column,
            'results': {},
            'models': {},
            'logs': [],
            'status': 'running'
        }
        
        self.training_runs[self.current_run_id] = run_data
        
        # Get appropriate models
        if self.problem_type == 'regression':
            models_to_train = self.regression_models
            self.log_message(f"🔢 Training {len(models_to_train)} regression models")
        else:
            models_to_train = self.classification_models
            self.log_message(f"🎯 Training {len(models_to_train)} classification models")
        
        best_score = -float('inf')
        successful_models = 0
        failed_models = 0
        
        for model_name, model_instance in models_to_train.items():
            self.log_message(f"🔄 Training {model_name}...")
            
            try:
                # Create fresh model instance
                if self.problem_type == 'regression':
                    fresh_model = self._create_fresh_regression_model(model_name)
                else:
                    fresh_model = self._create_fresh_classification_model(model_name)
                
                # Train the model
                self.log_message(f"   ⚙️ Fitting {model_name}...")
                fresh_model.fit(self.X_train, self.y_train)
                
                # Make predictions
                self.log_message(f"   🔮 Making predictions with {model_name}...")
                y_pred = fresh_model.predict(self.X_test)
                
                # Calculate metrics
                if self.problem_type == 'regression':
                    metrics = self._calculate_regression_metrics(y_pred, model_name)
                    primary_score = metrics['r2_score']
                else:
                    metrics = self._calculate_classification_metrics(y_pred, model_name)
                    primary_score = metrics['accuracy']
                
                # Store results
                self.training_runs[self.current_run_id]['results'][model_name] = metrics
                self.training_runs[self.current_run_id]['models'][model_name] = fresh_model
                self.trained_models[model_name] = fresh_model
                
                # Update legacy results for compatibility
                self.results[model_name] = metrics
                
                # Track best model
                if primary_score > best_score:
                    best_score = primary_score
                    self.best_model = fresh_model
                    self.best_model_name = model_name
                    self.log_message(f"   🏆 New best model: {model_name} (score: {primary_score:.4f})")
                
                successful_models += 1
                self.log_message(f"   ✅ {model_name} completed successfully")
                
            except Exception as e:
                failed_models += 1
                error_msg = str(e)
                self.log_message(f"   ❌ {model_name} failed: {error_msg}", "ERROR")
                
                # Store error in results
                error_result = self._create_error_result(error_msg)
                self.training_runs[self.current_run_id]['results'][model_name] = error_result
                self.results[model_name] = error_result
        
        # Update run status
        self.training_runs[self.current_run_id]['status'] = 'completed'
        self.training_runs[self.current_run_id]['best_model'] = self.best_model_name
        self.training_runs[self.current_run_id]['logs'] = self.training_logs.copy()
        
        # Final summary
        self.log_message(f"🏁 Training completed for run {self.current_run_id}")
        self.log_message(f"✅ Successful models: {successful_models}")
        self.log_message(f"❌ Failed models: {failed_models}")
        if self.best_model_name:
            self.log_message(f"🏆 Best model: {self.best_model_name}")
        
        # Return results for compatibility
        return self.results
    
    def get_run_results(self, run_id=None):
        """Get results for a specific run ID or current run"""
        if run_id is None:
            run_id = self.current_run_id
        
        if run_id not in self.training_runs:
            self.log_message(f"⚠️ Run ID {run_id} not found", "WARNING")
            return {}
        
        return self.training_runs[run_id]['results']
    
    def get_run_metadata(self, run_id=None):
        """Get metadata for a specific run"""
        if run_id is None:
            run_id = self.current_run_id
        
        if run_id not in self.training_runs:
            return {}
        
        run_data = self.training_runs[run_id]
        return {
            'id': run_data['id'],
            'timestamp': run_data['timestamp'],
            'problem_type': run_data['problem_type'],
            'dataset_shape': run_data['dataset_shape'],
            'features': run_data['features'],
            'target': run_data['target'],
            'status': run_data['status'],
            'best_model': run_data.get('best_model', None),
            'total_logs': len(run_data.get('logs', []))
        }
    
    def list_all_runs(self):
        """List all training runs"""
        return list(self.training_runs.keys())
    
    def get_run_logs(self, run_id=None):
        """Get logs for a specific run"""
        if run_id is None:
            run_id = self.current_run_id
        
        if run_id not in self.training_runs:
            return []
        
        return self.training_runs[run_id].get('logs', [])
    
    def _create_error_result(self, error_msg):
        """Create a standardized error result structure"""
        return {
            'error': error_msg,
            'accuracy': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1_score': 0.0,
            'r2_score': 0.0,
            'mse': float('inf'),
            'mae': float('inf'),
            'rmse': float('inf'),
            'status': 'Error'
        }
    
    def _create_fresh_regression_model(self, model_name):
        """Create a fresh instance of a regression model"""
        if 'Linear Regression' in model_name:
            return LinearRegression()
        elif 'Ridge' in model_name:
            return Ridge(alpha=1.0)
        elif 'Lasso' in model_name:
            return Lasso(alpha=1.0)
        elif 'Random Forest' in model_name:
            return RandomForestRegressor(n_estimators=100, random_state=42)
        elif 'Gradient Boosting' in model_name:
            return GradientBoostingRegressor(n_estimators=100, random_state=42)
        elif 'Support Vector' in model_name:
            return SVR(kernel='rbf')
        elif 'K-Neighbors' in model_name:
            return KNeighborsRegressor(n_neighbors=5)
        elif 'Decision Tree' in model_name:
            return DecisionTreeRegressor(random_state=42)
        else:
            return self.regression_models[model_name]
    
    def _create_fresh_classification_model(self, model_name):
        """Create a fresh instance of a classification model"""
        if 'Logistic Regression' in model_name:
            return LogisticRegression(random_state=42, max_iter=1000)
        elif 'Random Forest' in model_name:
            return RandomForestClassifier(n_estimators=100, random_state=42)
        elif 'Gradient Boosting' in model_name:
            return GradientBoostingClassifier(n_estimators=100, random_state=42)
        elif 'Support Vector' in model_name:
            return SVC(kernel='rbf', random_state=42)
        elif 'Naive Bayes' in model_name:
            return GaussianNB()
        elif 'K-Neighbors' in model_name:
            return KNeighborsClassifier(n_neighbors=5)
        elif 'Decision Tree' in model_name:
            return DecisionTreeClassifier(random_state=42)
        else:
            return self.classification_models[model_name]
    
    def _calculate_regression_metrics(self, y_pred, model_name):
        """Calculate regression metrics safely"""
        try:
            r2 = float(r2_score(self.y_test, y_pred))
            rmse = float(np.sqrt(mean_squared_error(self.y_test, y_pred)))
            mae = float(mean_absolute_error(self.y_test, y_pred))
            
            self.log_message(f"   📊 {model_name} - R²: {r2:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}")
            
            return {
                'r2_score': r2,
                'rmse': rmse,
                'mae': mae,
                'status': 'success'
            }
        except Exception as e:
            self.log_message(f"   ⚠️ Error calculating regression metrics for {model_name}: {str(e)}", "ERROR")
            return self._create_error_result(str(e))
    
    def _calculate_classification_metrics(self, y_pred, model_name):
        """Calculate classification metrics safely"""
        try:
            accuracy = float(accuracy_score(self.y_test, y_pred))
            
            # Safe metric calculation with fallbacks
            try:
                precision = float(precision_score(self.y_test, y_pred, average='weighted', zero_division=0))
                recall = float(recall_score(self.y_test, y_pred, average='weighted', zero_division=0))
                f1 = float(f1_score(self.y_test, y_pred, average='weighted', zero_division=0))
            except Exception:
                # Fallback for binary classification or problematic cases
                try:
                    precision = float(precision_score(self.y_test, y_pred, average='binary', zero_division=0))
                    recall = float(recall_score(self.y_test, y_pred, average='binary', zero_division=0))
                    f1 = float(f1_score(self.y_test, y_pred, average='binary', zero_division=0))
                except Exception:
                    # Ultimate fallback
                    precision = accuracy
                    recall = accuracy
                    f1 = accuracy
            
            self.log_message(f"   📊 {model_name} - Acc: {accuracy:.4f}, Prec: {precision:.4f}, Rec: {recall:.4f}, F1: {f1:.4f}")
            
            return {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'status': 'success'
            }
        except Exception as e:
            self.log_message(f"   ⚠️ Error calculating classification metrics for {model_name}: {str(e)}", "ERROR")
            return self._create_error_result(str(e))
    
    def _create_error_result(self, error_msg):
        """Create a standardized error result"""
        if self.problem_type == 'regression':
            return {
                'error': error_msg,
                'r2_score': 'Error',
                'rmse': 'Error',
                'mae': 'Error',
                'status': 'failed'
            }
        else:
            return {
                'error': error_msg,
                'accuracy': 'Error',
                'precision': 'Error',
                'recall': 'Error',
                'f1_score': 'Error',
                'status': 'failed'
            }
    
    def get_results_summary(self):
        """Get formatted results summary"""
        summary = []
        for name, metrics in self.results.items():
            if 'error' in metrics:
                if self.problem_type == 'regression':
                    summary.append({
                        'model': name,
                        'r2_score': 'Error',
                        'rmse': 'Error',
                        'mae': 'Error',
                        'status': 'Failed'
                    })
                else:
                    summary.append({
                        'model': name,
                        'accuracy': 'Error',
                        'precision': 'Error',
                        'recall': 'Error',
                        'f1_score': 'Error',
                        'status': 'Failed'
                    })
            else:
                try:
                    if self.problem_type == 'regression':
                        summary.append({
                            'model': name,
                            'r2_score': round(float(metrics['r2_score']), 4),
                            'rmse': round(float(metrics['rmse']), 4),
                            'mae': round(float(metrics['mae']), 4),
                            'status': 'Success',
                            'is_best': name == getattr(self, 'best_model_name', None)
                        })
                    else:
                        summary.append({
                            'model': name,
                            'accuracy': round(float(metrics['accuracy']), 4),
                            'precision': round(float(metrics['precision']), 4),
                            'recall': round(float(metrics['recall']), 4),
                            'f1_score': round(float(metrics['f1_score']), 4),
                            'status': 'Success',
                            'is_best': name == getattr(self, 'best_model_name', None)
                        })
                except (ValueError, TypeError, KeyError) as e:
                    print(f"⚠️ Error formatting results for {name}: {str(e)}")
                    # Fallback to error status
                    if self.problem_type == 'regression':
                        summary.append({
                            'model': name,
                            'r2_score': 'Error',
                            'rmse': 'Error',
                            'mae': 'Error',
                            'status': 'Failed'
                        })
                    else:
                        summary.append({
                            'model': name,
                            'accuracy': 'Error',
                            'precision': 'Error',
                            'recall': 'Error',
                            'f1_score': 'Error',
                            'status': 'Failed'
                        })
        
        # Sort by primary metric (R2 for regression, accuracy for classification)
        try:
            if self.problem_type == 'regression':
                summary = sorted(summary, key=lambda x: x['r2_score'] if x['r2_score'] != 'Error' else -float('inf'), reverse=True)
            else:
                summary = sorted(summary, key=lambda x: x['accuracy'] if x['accuracy'] != 'Error' else -float('inf'), reverse=True)
        except Exception as e:
            print(f"⚠️ Error sorting results: {str(e)}")
        
        return summary
    
    def predict(self, input_data, model_name=None):
        """Make prediction using specified model or best model with proper preprocessing"""
        if model_name is None:
            model_name = self.best_model_name
        
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not found or not trained")
        
        if not hasattr(self, 'preprocessing_info'):
            raise ValueError("Preprocessing information not available. Please retrain the model.")
        
        model = self.trained_models[model_name]
        
        # Convert input to DataFrame
        if isinstance(input_data, dict):
            input_df = pd.DataFrame([input_data])
        elif isinstance(input_data, pd.DataFrame):
            input_df = input_data.copy()
        elif isinstance(input_data, (list, np.ndarray)):
            input_df = pd.DataFrame(input_data, columns=self.feature_columns)
        else:
            raise ValueError("Input data must be dict, DataFrame, list, or numpy array")
        
        # Ensure we have the original feature columns
        original_features = self.preprocessing_info['categorical_features'] + self.preprocessing_info['numeric_features']
        missing_features = [col for col in original_features if col not in input_df.columns]
        
        if missing_features:
            raise ValueError(f"Missing features in input data: {missing_features}")
        
        # Select only the features that were used in training
        input_df = input_df[original_features]
        
        # Apply the same preprocessing as training
        processed_input = self._preprocess_features(input_df)
        
        # Ensure the processed input has the same columns as training data
        training_columns = self.X_train.columns
        for col in training_columns:
            if col not in processed_input.columns:
                processed_input[col] = 0  # Add missing dummy variables as 0
        
        # Reorder columns to match training data
        processed_input = processed_input[training_columns]
        
        # Make prediction
        prediction = model.predict(processed_input)
        
        # Decode prediction if target was encoded
        if hasattr(self, 'target_encoder') and self.target_encoder is not None:
            prediction = self.target_encoder.inverse_transform(prediction.astype(int))
        
        return prediction[0] if len(prediction) == 1 else prediction
    
    def evaluate_model(self, model_name=None, detailed=True):
        """Comprehensive model evaluation with detailed metrics"""
        if model_name is None:
            model_name = self.best_model_name
        
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not found or not trained")
        
        model = self.trained_models[model_name]
        y_pred = model.predict(self.X_test)
        
        self.log_message(f"🔍 Evaluating model: {model_name}")
        
        evaluation = {
            'model_name': model_name,
            'problem_type': self.problem_type,
            'test_samples': len(self.y_test)
        }
        
        if self.problem_type == 'regression':
            # Regression metrics
            r2 = r2_score(self.y_test, y_pred)
            mse = mean_squared_error(self.y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(self.y_test, y_pred)
            
            # Additional regression metrics
            mean_target = np.mean(self.y_test)
            mape = np.mean(np.abs((self.y_test - y_pred) / np.maximum(np.abs(self.y_test), 1e-8))) * 100
            
            evaluation.update({
                'r2_score': float(r2),
                'mse': float(mse),
                'rmse': float(rmse),
                'mae': float(mae),
                'mape': float(mape),
                'mean_target': float(mean_target),
                'prediction_std': float(np.std(y_pred)),
                'target_std': float(np.std(self.y_test))
            })
            
            self.log_message(f"📊 R² Score: {r2:.4f}")
            self.log_message(f"📊 RMSE: {rmse:.4f}")
            self.log_message(f"📊 MAE: {mae:.4f}")
            self.log_message(f"📊 MAPE: {mape:.2f}%")
            
        else:
            # Classification metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            
            # Handle different averaging strategies
            try:
                precision = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
                recall = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
                f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
            except:
                precision = precision_score(self.y_test, y_pred, average='macro', zero_division=0)
                recall = recall_score(self.y_test, y_pred, average='macro', zero_division=0)
                f1 = f1_score(self.y_test, y_pred, average='macro', zero_division=0)
            
            # Class distribution
            unique_classes = len(np.unique(self.y_test))
            class_distribution = np.bincount(self.y_test.astype(int) if self.y_test.dtype != 'object' else pd.Categorical(self.y_test).codes)
            
            evaluation.update({
                'accuracy': float(accuracy),
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1),
                'unique_classes': int(unique_classes),
                'class_distribution': class_distribution.tolist()
            })
            
            self.log_message(f"🎯 Accuracy: {accuracy:.4f}")
            self.log_message(f"🎯 Precision: {precision:.4f}")
            self.log_message(f"🎯 Recall: {recall:.4f}")
            self.log_message(f"🎯 F1-Score: {f1:.4f}")
            self.log_message(f"🎯 Classes: {unique_classes}")
        
        if detailed:
            try:
                # Feature importance (if available)
                if hasattr(model, 'feature_importances_'):
                    feature_importance = dict(zip(self.X_train.columns, model.feature_importances_))
                    top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]
                    evaluation['top_features'] = top_features
                    self.log_message(f"🔝 Top 3 features: {[f[0] for f in top_features[:3]]}")
                
                # Model parameters
                evaluation['model_params'] = model.get_params()
                
            except Exception as e:
                self.log_message(f"⚠️ Could not extract additional details: {str(e)}", "WARNING")
        
        return evaluation
    
    def compare_models(self):
        """Compare all trained models and return comprehensive comparison"""
        if not self.trained_models:
            raise ValueError("No models have been trained yet")
        
        self.log_message("📈 Comparing all trained models...")
        
        comparisons = []
        
        for model_name in self.trained_models.keys():
            try:
                evaluation = self.evaluate_model(model_name, detailed=False)
                evaluation['is_best'] = model_name == self.best_model_name
                comparisons.append(evaluation)
            except Exception as e:
                self.log_message(f"⚠️ Error evaluating {model_name}: {str(e)}", "WARNING")
        
        # Sort by primary metric
        if self.problem_type == 'regression':
            comparisons = sorted(comparisons, key=lambda x: x.get('r2_score', -float('inf')), reverse=True)
        else:
            comparisons = sorted(comparisons, key=lambda x: x.get('accuracy', -float('inf')), reverse=True)
        
        self.log_message(f"✅ Model comparison completed for {len(comparisons)} models")
        
        return comparisons
    
    def save_model(self, model_name=None, save_path='./models'):
        """Save the best model or specified model"""
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        
        if model_name is None:
            model_name = self.best_model_name
        
        if model_name not in self.trained_models:
            raise ValueError(f"Model {model_name} not found")
        
        model_path = os.path.join(save_path, f'{model_name.replace(" ", "_").lower()}_model.joblib')
        joblib.dump(self.trained_models[model_name], model_path)
        
        # Save metadata
        metadata = {
            'model_name': model_name,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'metrics': self.results[model_name],
            'timestamp': datetime.now().isoformat()
        }
        
        metadata_path = os.path.join(save_path, f'{model_name.replace(" ", "_").lower()}_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        return model_path, metadata_path
    
    def load_model(self, model_path, metadata_path):
        """Load a saved model"""
        model = joblib.load(model_path)
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        self.feature_columns = metadata['feature_columns']
        self.target_column = metadata['target_column']
        model_name = metadata['model_name']
        self.trained_models[model_name] = model
        self.best_model = model
        self.best_model_name = model_name
        
        return model, metadata
    
    def create_visualization(self):
        """Create visualization of model performance"""
        if not self.results:
            return None
        
        # Extract metrics for plotting
        models = []
        r2_scores = []
        rmse_scores = []
        mae_scores = []
        
        for name, metrics in self.results.items():
            if 'error' not in metrics:
                models.append(name)
                r2_scores.append(metrics['r2_score'])
                rmse_scores.append(metrics['rmse'])
                mae_scores.append(metrics['mae'])
        
        # Create subplots
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # R2 Score
        axes[0].bar(models, r2_scores, color='skyblue')
        axes[0].set_title('R² Score Comparison')
        axes[0].set_ylabel('R² Score')
        axes[0].tick_params(axis='x', rotation=45)
        
        # RMSE
        axes[1].bar(models, rmse_scores, color='lightcoral')
        axes[1].set_title('RMSE Comparison')
        axes[1].set_ylabel('RMSE')
        axes[1].tick_params(axis='x', rotation=45)
        
        # MAE
        axes[2].bar(models, mae_scores, color='lightgreen')
        axes[2].set_title('MAE Comparison')
        axes[2].set_ylabel('MAE')
        axes[2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        # Convert to base64 string for web display
        img = io.BytesIO()
        plt.savefig(img, format='png', bbox_inches='tight')
        img.seek(0)
        plot_url = base64.b64encode(img.getvalue()).decode()
        plt.close()
        
        return plot_url
    
    def check_docker_status(self):
        """Check if Docker is installed and running"""
        try:
            import subprocess
            import socket
            
            # First, check if we're running inside a Docker container
            if self._is_running_in_docker():
                # If we're in a container, we assume Docker is available on the host
                return {
                    'status': 'ready',
                    'message': 'Running in Docker container - Docker available on host',
                    'version': 'Available on host system'
                }
            
            # If not in container, check Docker normally
            # Check if Docker is installed
            result = subprocess.run(['docker', '--version'], 
                                  capture_output=True, text=True, timeout=10)
            if result.returncode != 0:
                return {'status': 'not_installed', 'message': 'Docker is not installed'}
            
            docker_version = result.stdout.strip()
            
            # Check if Docker daemon is running
            result = subprocess.run(['docker', 'info'], 
                                  capture_output=True, text=True, timeout=10)
            if result.returncode != 0:
                return {
                    'status': 'not_running', 
                    'message': 'Docker is installed but not running. Please start Docker Desktop.',
                    'version': docker_version
                }
            
            return {
                'status': 'ready',
                'message': 'Docker is installed and running',
                'version': docker_version
            }
            
        except FileNotFoundError:
            return {'status': 'not_installed', 'message': 'Docker is not installed'}
        except subprocess.TimeoutExpired:
            return {'status': 'timeout', 'message': 'Docker command timed out'}
        except Exception as e:
            return {'status': 'error', 'message': f'Error checking Docker: {str(e)}'}
    
    def _serialize_preprocessing_info(self, preprocessing_info):
        """Serialize preprocessing info to JSON-compatible format"""
        if not preprocessing_info:
            return {}
        
        serialized = {}
        for key, value in preprocessing_info.items():
            if key == 'original_feature_types':
                # Convert pandas dtypes to strings
                serialized[key] = {k: str(v) for k, v in value.items()} if value else {}
            elif key == 'original_target_type':
                # Convert pandas dtype to string
                serialized[key] = str(value) if value is not None else None
            elif key == 'target_encoder':
                # Skip target encoder as it's not JSON serializable
                serialized[key] = None
            else:
                serialized[key] = value
        
        return serialized
    
    def _serialize_metrics(self, metrics):
        """Serialize model metrics to JSON-compatible format"""
        if not metrics:
            return {}
        
        serialized = {}
        for key, value in metrics.items():
            if isinstance(value, (np.floating, np.integer)):
                serialized[key] = float(value)
            elif isinstance(value, np.ndarray):
                serialized[key] = value.tolist()
            elif hasattr(value, 'dtype'):
                # Handle pandas/numpy objects
                try:
                    serialized[key] = float(value)
                except (ValueError, TypeError):
                    serialized[key] = str(value)
            else:
                serialized[key] = value
        
        return serialized
    
    def _is_running_in_docker(self):
        """Check if the current process is running inside a Docker container"""
        try:
            # Method 1: Check for .dockerenv file
            if os.path.exists('/.dockerenv'):
                return True
            
            # Method 2: Check cgroup for docker
            try:
                with open('/proc/1/cgroup', 'r') as f:
                    content = f.read()
                    if 'docker' in content or 'containerd' in content:
                        return True
            except:
                pass
            
            # Method 3: Check hostname pattern (often docker container IDs)
            import socket
            hostname = socket.gethostname()
            if len(hostname) == 12 and hostname.isalnum():
                return True
                
            return False
        except:
            return False
    
    def export_model_deployment(self, model_name=None, export_path='./exported_model'):
        """Export model with complete Docker deployment package"""
        # Check Docker status first
        docker_status = self.check_docker_status()
        if docker_status['status'] != 'ready':
            error_msg = f"Docker check failed: {docker_status['message']}"
            if docker_status['status'] == 'not_installed':
                error_msg += "\n\nPlease install Docker Desktop from: https://www.docker.com/products/docker-desktop"
            elif docker_status['status'] == 'not_running':
                error_msg += "\n\nPlease start Docker Desktop and try again."
            
            self.log_message(error_msg, "ERROR")
            return {'success': False, 'error': error_msg}
        
        self.log_message(f"✅ Docker status: {docker_status['message']}")
        
        # Use best model if none specified
        if model_name is None:
            model_name = self.best_model_name
        
        if model_name not in self.trained_models:
            error_msg = f"Model '{model_name}' not found or not trained"
            self.log_message(error_msg, "ERROR")
            return {'success': False, 'error': error_msg}
        
        try:
            import zipfile
            import shutil
            
            # Create export directory
            if os.path.exists(export_path):
                shutil.rmtree(export_path)
            os.makedirs(export_path)
            
            self.log_message(f"📦 Creating deployment package for model: {model_name}")
            
            # 1. Save the model
            model_filename = f"{model_name.replace(' ', '_').lower()}_model.joblib"
            model_path = os.path.join(export_path, model_filename)
            joblib.dump(self.trained_models[model_name], model_path)
            
            # 2. Create model metadata
            metadata = {
                'model_name': model_name,
                'problem_type': self.problem_type,
                'feature_columns': self.feature_columns,
                'target_column': self.target_column,
                'preprocessing_info': self._serialize_preprocessing_info(getattr(self, 'preprocessing_info', {})),
                'model_metrics': self._serialize_metrics(self.results.get(model_name, {})),
                'export_timestamp': datetime.now().isoformat(),
                'exported_by': 'JALENDAR REDDY MLOps Platform'
            }
            
            metadata_path = os.path.join(export_path, 'model_metadata.json')
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            # 3. Create prediction API script
            self._create_prediction_api(export_path, model_filename, metadata)
            
            # 4. Create Dockerfile
            self._create_deployment_dockerfile(export_path, model_filename)
            
            # 5. Create requirements.txt
            self._create_deployment_requirements(export_path)
            
            # 6. Create docker-compose.yml
            self._create_deployment_compose(export_path, model_name)
            
            # 7. Create setup scripts
            self._create_setup_scripts(export_path, model_name)
            
            # 8. Create README with instructions
            self._create_deployment_readme(export_path, model_name, docker_status['version'])
            
            # 9. Create ZIP package
            zip_filename = f"{model_name.replace(' ', '_').lower()}_deployment_package.zip"
            zip_path = os.path.join(os.path.dirname(export_path), zip_filename)
            
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                for root, dirs, files in os.walk(export_path):
                    for file in files:
                        file_path = os.path.join(root, file)
                        arcname = os.path.relpath(file_path, export_path)
                        zipf.write(file_path, arcname)
            
            self.log_message(f"📦 Deployment package created: {zip_path}")
            self.log_message(f"📁 Extracted files in: {export_path}")
            
            return {
                'success': True,
                'zip_path': zip_path,
                'export_path': export_path,
                'model_name': model_name,
                'docker_status': docker_status
            }
            
        except Exception as e:
            error_msg = f"Export failed: {str(e)}"
            self.log_message(error_msg, "ERROR")
            return {'success': False, 'error': error_msg}
    
    def _create_prediction_api(self, export_path, model_filename, metadata):
        """Create FastAPI prediction service"""
        api_content = f'''"""
ML Model Prediction API
Developed by JALENDAR REDDY
© 2025 JALENDAR REDDY - All Rights Reserved

Model: {metadata['model_name']}
Problem Type: {metadata['problem_type']}
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import json
from typing import Dict, List, Union
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ML Model Prediction API",
    description="API for {metadata['model_name']} model predictions",
    version="1.0.0",
    contact={{"name": "JALENDAR REDDY", "email": "jalendar@example.com"}}
)

# Load model and metadata
try:
    model = joblib.load("{model_filename}")
    with open("model_metadata.json", "r") as f:
        model_metadata = json.load(f)
    logger.info(f"Model loaded successfully: {{model_metadata['model_name']}}")
except Exception as e:
    logger.error(f"Failed to load model: {{e}}")
    raise e

class PredictionInput(BaseModel):
    """Input data for prediction"""
    {self._generate_input_schema(metadata['feature_columns'])}

class PredictionResponse(BaseModel):
    """Prediction response"""
    prediction: Union[float, int, str]
    model_name: str
    confidence: float = None
    timestamp: str

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {{
        "message": "ML Model Prediction API",
        "model_name": model_metadata["model_name"],
        "problem_type": model_metadata["problem_type"],
        "version": "1.0.0",
        "developed_by": "JALENDAR REDDY"
    }}

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {{"status": "healthy", "model_loaded": True}}

@app.get("/model-info")
async def get_model_info():
    """Get model information"""
    return {{
        "model_name": model_metadata["model_name"],
        "problem_type": model_metadata["problem_type"],
        "feature_columns": model_metadata["feature_columns"],
        "target_column": model_metadata["target_column"],
        "export_timestamp": model_metadata["export_timestamp"],
        "metrics": model_metadata.get("model_metrics", {{}})
    }}

@app.post("/predict", response_model=PredictionResponse)
async def predict(input_data: PredictionInput):
    """Make prediction"""
    try:
        # Convert input to DataFrame
        input_dict = input_data.dict()
        input_df = pd.DataFrame([input_dict])
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        
        # Calculate confidence if possible (for classification)
        confidence = None
        if hasattr(model, 'predict_proba') and model_metadata['problem_type'] == 'classification':
            try:
                probabilities = model.predict_proba(input_df)[0]
                confidence = float(max(probabilities))
            except:
                confidence = None
        
        return PredictionResponse(
            prediction=float(prediction) if isinstance(prediction, (int, float, np.number)) else str(prediction),
            model_name=model_metadata["model_name"],
            confidence=confidence,
            timestamp=pd.Timestamp.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Prediction failed: {{e}}")
        raise HTTPException(status_code=400, detail=f"Prediction failed: {{str(e)}}")

@app.post("/batch-predict")
async def batch_predict(input_data: List[Dict]):
    """Make batch predictions"""
    try:
        # Convert to DataFrame
        input_df = pd.DataFrame(input_data)
        
        # Make predictions
        predictions = model.predict(input_df)
        
        results = []
        for i, pred in enumerate(predictions):
            confidence = None
            if hasattr(model, 'predict_proba') and model_metadata['problem_type'] == 'classification':
                try:
                    probabilities = model.predict_proba(input_df.iloc[[i]])[0]
                    confidence = float(max(probabilities))
                except:
                    confidence = None
            
            results.append({{
                "index": i,
                "prediction": float(pred) if isinstance(pred, (int, float, np.number)) else str(pred),
                "confidence": confidence
            }})
        
        return {{
            "predictions": results,
            "model_name": model_metadata["model_name"],
            "total_predictions": len(results),
            "timestamp": pd.Timestamp.now().isoformat()
        }}
        
    except Exception as e:
        logger.error(f"Batch prediction failed: {{e}}")
        raise HTTPException(status_code=400, detail=f"Batch prediction failed: {{str(e)}}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
'''
        
        api_path = os.path.join(export_path, 'prediction_api.py')
        with open(api_path, 'w') as f:
            f.write(api_content)
    
    def _generate_input_schema(self, feature_columns):
        """Generate Pydantic schema for input validation"""
        schema_lines = []
        for col in feature_columns:
            # Clean column name for Python variable
            clean_col = col.replace(' ', '_').replace('-', '_').replace('.', '_')
            schema_lines.append(f"    {clean_col}: float  # {col}")
        
        return '\n'.join(schema_lines)
    
    def _create_deployment_dockerfile(self, export_path, model_filename):
        """Create Dockerfile for deployment"""
        dockerfile_content = '''# ML Model Deployment Container
# Developed by JALENDAR REDDY
FROM python:3.11-slim

LABEL maintainer="JALENDAR REDDY <jalendar@example.com>"
LABEL description="ML Model Prediction API"

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    gcc \\
    g++ \\
    curl \\
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd --create-home --shell /bin/bash mlapi

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \\
    pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Set ownership
RUN chown -R mlapi:mlapi /app

# Switch to non-root user
USER mlapi

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \\
    CMD curl -f http://localhost:8000/health || exit 1

# Start the application
CMD ["uvicorn", "prediction_api:app", "--host", "0.0.0.0", "--port", "8000"]
'''
        
        dockerfile_path = os.path.join(export_path, 'Dockerfile')
        with open(dockerfile_path, 'w') as f:
            f.write(dockerfile_content)
    
    def _create_deployment_requirements(self, export_path):
        """Create requirements.txt for deployment"""
        requirements_content = '''# ML Model Deployment Requirements
# Developed by JALENDAR REDDY

# FastAPI and dependencies
fastapi==0.104.1
uvicorn[standard]==0.24.0
pydantic==2.5.0

# ML and data processing
scikit-learn==1.3.2
pandas==2.1.4
numpy==1.24.4
joblib==1.3.2

# Additional utilities
python-multipart==0.0.6
python-json-logger==2.0.7
'''
        
        requirements_path = os.path.join(export_path, 'requirements.txt')
        with open(requirements_path, 'w') as f:
            f.write(requirements_content)
    
    def _create_deployment_compose(self, export_path, model_name):
        """Create docker-compose.yml"""
        compose_content = f'''# Docker Compose for ML Model Deployment
# Developed by JALENDAR REDDY

version: '3.8'

services:
  ml-model-api:
    build: .
    container_name: {model_name.replace(' ', '_').lower()}_api
    ports:
      - "8000:8000"
    environment:
      - PYTHONUNBUFFERED=1
      - MODEL_NAME={model_name}
    volumes:
      - ./logs:/app/logs
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 40s
    networks:
      - ml-network

networks:
  ml-network:
    driver: bridge

volumes:
  ml-logs:
    driver: local
'''
        
        compose_path = os.path.join(export_path, 'docker-compose.yml')
        with open(compose_path, 'w') as f:
            f.write(compose_content)
    
    def _create_setup_scripts(self, export_path, model_name):
        """Create setup scripts for Windows and Unix"""
        
        # Windows batch script
        bat_content = f'''@echo off
REM ML Model Deployment Setup Script for Windows
REM Developed by JALENDAR REDDY

echo ====================================
echo ML Model Deployment Setup
echo Model: {model_name}
echo Developed by: JALENDAR REDDY
echo ====================================

REM Check if Docker is installed
docker --version >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Docker is not installed!
    echo Please install Docker Desktop from: https://www.docker.com/products/docker-desktop
    echo Then restart this script.
    pause
    exit /b 1
)

echo [INFO] Docker is installed.

REM Check if Docker is running
docker info >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Docker is not running!
    echo Please start Docker Desktop and try again.
    pause
    exit /b 1
)

echo [INFO] Docker is running.

REM Build and start the model API
echo [INFO] Building Docker image...
docker-compose build

if %ERRORLEVEL% neq 0 (
    echo [ERROR] Failed to build Docker image!
    pause
    exit /b 1
)

echo [INFO] Starting model API...
docker-compose up -d

if %ERRORLEVEL% neq 0 (
    echo [ERROR] Failed to start model API!
    pause
    exit /b 1
)

echo ====================================
echo [SUCCESS] Model API is running!
echo API URL: http://localhost:8000
echo API Docs: http://localhost:8000/docs
echo Health Check: http://localhost:8000/health
echo ====================================

REM Wait a bit for the service to start
timeout /t 5 /nobreak >nul

REM Check if service is healthy
echo [INFO] Checking service health...
curl -f http://localhost:8000/health >nul 2>&1
if %ERRORLEVEL% equ 0 (
    echo [SUCCESS] Model API is healthy and ready!
    echo Opening API documentation...
    start http://localhost:8000/docs
) else (
    echo [WARNING] Service may still be starting. Check manually at http://localhost:8000/health
)

echo.
echo To stop the service, run: docker-compose down
echo To view logs, run: docker-compose logs -f
pause
'''
        
        bat_path = os.path.join(export_path, 'deploy.bat')
        with open(bat_path, 'w') as f:
            f.write(bat_content)
        
        # Unix shell script
        sh_content = f'''#!/bin/bash
# ML Model Deployment Setup Script for Unix/Linux/macOS
# Developed by JALENDAR REDDY

set -e  # Exit on any error

echo "===================================="
echo "ML Model Deployment Setup"
echo "Model: {model_name}"
echo "Developed by: JALENDAR REDDY"
echo "===================================="

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "[ERROR] Docker is not installed!"
    echo "Please install Docker from: https://www.docker.com/get-started"
    echo "Then restart this script."
    exit 1
fi

echo "[INFO] Docker is installed."

# Check if Docker is running
if ! docker info &> /dev/null; then
    echo "[ERROR] Docker is not running!"
    echo "Please start Docker and try again."
    exit 1
fi

echo "[INFO] Docker is running."

# Build and start the model API
echo "[INFO] Building Docker image..."
docker-compose build

echo "[INFO] Starting model API..."
docker-compose up -d

echo "===================================="
echo "[SUCCESS] Model API is running!"
echo "API URL: http://localhost:8000"
echo "API Docs: http://localhost:8000/docs"
echo "Health Check: http://localhost:8000/health"
echo "===================================="

# Wait a bit for the service to start
echo "[INFO] Waiting for service to start..."
sleep 5

# Check if service is healthy
echo "[INFO] Checking service health..."
if curl -f http://localhost:8000/health &> /dev/null; then
    echo "[SUCCESS] Model API is healthy and ready!"
    echo "Opening API documentation..."
    
    # Try to open browser (works on macOS and many Linux distributions)
    if command -v open &> /dev/null; then
        open http://localhost:8000/docs
    elif command -v xdg-open &> /dev/null; then
        xdg-open http://localhost:8000/docs
    else
        echo "Please open http://localhost:8000/docs in your browser"
    fi
else
    echo "[WARNING] Service may still be starting. Check manually at http://localhost:8000/health"
fi

echo ""
echo "To stop the service, run: docker-compose down"
echo "To view logs, run: docker-compose logs -f"
'''
        
        sh_path = os.path.join(export_path, 'deploy.sh')
        with open(sh_path, 'w') as f:
            f.write(sh_content)
        
        # Make shell script executable
        import stat
        st = os.stat(sh_path)
        os.chmod(sh_path, st.st_mode | stat.S_IEXEC)
    
    def _create_deployment_readme(self, export_path, model_name, docker_version):
        """Create comprehensive README"""
        readme_content = f'''# {model_name} - ML Model Deployment Package

**Developed by JALENDAR REDDY**  
© 2025 JALENDAR REDDY - All Rights Reserved

## Overview

This package contains a complete Docker-based deployment solution for the **{model_name}** machine learning model. The package includes:

- Pre-trained ML model
- FastAPI-based prediction service
- Docker containerization
- Automated setup scripts
- Complete documentation

## Package Contents

```
{model_name.replace(' ', '_').lower()}_deployment_package/
├── {model_name.replace(' ', '_').lower()}_model.joblib     # Trained ML model
├── model_metadata.json        # Model configuration and metadata
├── prediction_api.py          # FastAPI prediction service
├── Dockerfile                 # Docker container definition
├── docker-compose.yml         # Docker Compose configuration
├── requirements.txt           # Python dependencies
├── deploy.bat                 # Windows deployment script
├── deploy.sh                  # Unix/Linux/macOS deployment script
└── README.md                  # This documentation
```

## Prerequisites

### Docker Requirements
- **Docker Desktop**: {docker_version}
- **Docker Compose**: Included with Docker Desktop
- **Minimum RAM**: 2GB available
- **Disk Space**: 1GB free space

### System Requirements
- **Windows**: Windows 10/11 with WSL2
- **macOS**: macOS 10.15 or later
- **Linux**: Ubuntu 18.04+ or equivalent

## Quick Start

### Option 1: Automated Setup (Recommended)

#### Windows Users:
1. Extract the deployment package
2. Double-click `deploy.bat` or run from Command Prompt:
   ```cmd
   deploy.bat
   ```

#### Unix/Linux/macOS Users:
1. Extract the deployment package
2. Open Terminal in the package directory
3. Run the deployment script:
   ```bash
   chmod +x deploy.sh
   ./deploy.sh
   ```

### Option 2: Manual Setup

1. **Verify Docker Installation**:
   ```bash
   docker --version
   docker-compose --version
   ```

2. **Build the Docker Image**:
   ```bash
   docker-compose build
   ```

3. **Start the Service**:
   ```bash
   docker-compose up -d
   ```

4. **Verify Deployment**:
   ```bash
   curl http://localhost:8000/health
   ```

## API Usage

### Access Points
- **API Base URL**: http://localhost:8000
- **Interactive Docs**: http://localhost:8000/docs
- **API Schema**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/health

### Making Predictions

#### Single Prediction
```bash
curl -X POST "http://localhost:8000/predict" \\
     -H "Content-Type: application/json" \\
     -d '{{{self._generate_example_payload()}}}'
```

#### Batch Predictions
```bash
curl -X POST "http://localhost:8000/batch-predict" \\
     -H "Content-Type: application/json" \\
     -d '[{{{self._generate_example_payload()}}}, {{{self._generate_example_payload()}}}]'
```

### Python Client Example
```python
import requests
import json

# API endpoint
url = "http://localhost:8000/predict"

# Sample input data
data = {{{self._generate_example_payload()}}}

# Make prediction
response = requests.post(url, json=data)
result = response.json()

print(f"Prediction: {{result['prediction']}}")
print(f"Model: {{result['model_name']}}")
```

## Model Information

- **Model Name**: {model_name}
- **Problem Type**: {self.problem_type}
- **Features**: {len(self.feature_columns)} input features
- **Target**: {self.target_column}

### Input Features
{self._format_feature_list()}

## Management Commands

### View Logs
```bash
docker-compose logs -f
```

### Stop Service
```bash
docker-compose down
```

### Restart Service
```bash
docker-compose restart
```

### Update Model
1. Replace `{model_name.replace(' ', '_').lower()}_model.joblib` with new model
2. Update `model_metadata.json` if needed
3. Rebuild and restart:
   ```bash
   docker-compose down
   docker-compose build
   docker-compose up -d
   ```

## Troubleshooting

### Docker Issues
- **Docker not installed**: Install Docker Desktop from https://www.docker.com/products/docker-desktop
- **Docker not running**: Start Docker Desktop application
- **Permission denied**: Run commands with appropriate permissions

### API Issues
- **Port 8000 in use**: Change port in `docker-compose.yml`
- **Service not responding**: Check logs with `docker-compose logs`
- **Health check failing**: Wait for service startup (up to 60 seconds)

### Performance Tuning
- **Memory limits**: Adjust in `docker-compose.yml`
- **CPU allocation**: Configure Docker Desktop resources
- **Concurrent requests**: Modify uvicorn workers in Dockerfile

## Production Deployment

For production environments, consider:

1. **Security**:
   - Use HTTPS/TLS certificates
   - Implement authentication
   - Set up API rate limiting

2. **Scalability**:
   - Use load balancers
   - Implement horizontal scaling
   - Add monitoring and logging

3. **Reliability**:
   - Set up health monitoring
   - Implement backup strategies
   - Configure auto-restart policies

## Support

For technical support or questions:
- **Developer**: JALENDAR REDDY
- **Email**: jalendar@example.com
- **Documentation**: http://localhost:8000/docs (when running)

## License

© 2025 JALENDAR REDDY - All Rights Reserved

This ML model deployment package is proprietary software. Unauthorized copying, distribution, or modification is prohibited.

---

**Generated**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  
**Platform**: Docker-based ML Model Deployment  
**Version**: 1.0.0
'''
        
        readme_path = os.path.join(export_path, 'README.md')
        with open(readme_path, 'w') as f:
            f.write(readme_content)
    
    def _generate_example_payload(self):
        """Generate example JSON payload for API documentation"""
        if not hasattr(self, 'feature_columns') or not self.feature_columns:
            return '"feature1": 1.0, "feature2": 2.0'
        
        # Use sample values from training data if available
        try:
            if hasattr(self, 'X_train') and self.X_train is not None:
                sample_row = self.X_train.iloc[0]
                payload_items = []
                for i, col in enumerate(self.feature_columns):
                    clean_col = col.replace(' ', '_').replace('-', '_').replace('.', '_')
                    if i < len(sample_row):
                        value = float(sample_row.iloc[i])
                        payload_items.append(f'"{clean_col}": {value}')
                    else:
                        payload_items.append(f'"{clean_col}": 1.0')
                return ', '.join(payload_items[:5])  # Limit to first 5 features
        except:
            pass
        
        # Fallback to generic example
        payload_items = []
        for i, col in enumerate(self.feature_columns[:5]):  # Limit to first 5
            clean_col = col.replace(' ', '_').replace('-', '_').replace('.', '_')
            payload_items.append(f'"{clean_col}": {i + 1}.0')
        
        return ', '.join(payload_items)
    
    def _format_feature_list(self):
        """Format feature list for documentation"""
        if not hasattr(self, 'feature_columns') or not self.feature_columns:
            return "- No features available"
        
        feature_list = []
        for i, col in enumerate(self.feature_columns):
            feature_list.append(f"{i+1}. `{col}`")
        
        return '\n'.join(feature_list)


if __name__ == "__main__":
    # Example usage
    trainer = MLModelTrainer()
    
    # Load sample data
    df = trainer.load_sample_data('diabetes')
    print("Sample data loaded:")
    print(df.head())
    
    # Prepare data
    feature_columns = [col for col in df.columns if col != 'target']
    trainer.prepare_data(df, feature_columns, 'target')
    
    # Train models
    results = trainer.train_all_models()
    
    # Print results
    summary = trainer.get_results_summary()
    print("\nModel Performance Summary:")
    for result in summary:
        print(f"{result['model']}: R²={result['r2_score']}, RMSE={result['rmse']}, MAE={result['mae']}")
    
    # Save best model
    model_path, metadata_path = trainer.save_model()
    print(f"\nBest model saved: {trainer.best_model_name}")
    
    # Make a prediction
    sample_input = {col: df[col].mean() for col in feature_columns}
    prediction = trainer.predict(sample_input)
    print(f"Sample prediction: {prediction}")
