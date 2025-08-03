import os
from typing import Dict, Any

class Config:
    """Application configuration class"""
    
    # Flask Configuration
    SECRET_KEY = os.environ.get('SECRET_KEY', 'dev-key-change-in-production')
    FLASK_ENV = os.environ.get('FLASK_ENV', 'development')
    DEBUG = os.environ.get('FLASK_DEBUG', 'False').lower() == 'true'
    
    # File Upload Settings
    MAX_CONTENT_LENGTH = int(os.environ.get('MAX_CONTENT_LENGTH', 16 * 1024 * 1024))  # 16MB
    UPLOAD_FOLDER = os.environ.get('UPLOAD_FOLDER', 'uploads')
    MODELS_FOLDER = os.environ.get('MODELS_FOLDER', 'models')
    STATIC_FOLDER = os.environ.get('STATIC_FOLDER', 'static')
    
    # Server Settings
    HOST = os.environ.get('HOST', '0.0.0.0')
    PORT = int(os.environ.get('PORT', 5000))
    WORKERS = int(os.environ.get('WORKERS', 4))
    
    # ML Settings
    DEFAULT_TEST_SIZE = float(os.environ.get('DEFAULT_TEST_SIZE', 0.2))
    RANDOM_STATE = int(os.environ.get('RANDOM_STATE', 42))
    MAX_MODELS_TO_TRAIN = int(os.environ.get('MAX_MODELS_TO_TRAIN', 10))
    MAX_DATASET_ROWS = int(os.environ.get('MAX_DATASET_ROWS', 100000))
    
    # File Settings
    ALLOWED_EXTENSIONS = set(os.environ.get('ALLOWED_EXTENSIONS', 'csv').split(','))
    
    # Export Settings
    EXPORT_INCLUDE_DATASET = os.environ.get('EXPORT_INCLUDE_DATASET', 'True').lower() == 'true'
    EXPORT_INCLUDE_REQUIREMENTS = os.environ.get('EXPORT_INCLUDE_REQUIREMENTS', 'True').lower() == 'true'
    EXPORT_INCLUDE_INFERENCE_SCRIPT = os.environ.get('EXPORT_INCLUDE_INFERENCE_SCRIPT', 'True').lower() == 'true'
    
    # Performance Settings
    ENABLE_VISUALIZATION = os.environ.get('ENABLE_VISUALIZATION', 'True').lower() == 'true'
    PLOT_DPI = int(os.environ.get('PLOT_DPI', 100))
    PLOT_FORMAT = os.environ.get('PLOT_FORMAT', 'png')
    
    @classmethod
    def get_model_config(cls) -> Dict[str, Any]:
        """Get model-specific configuration"""
        return {
            'test_size': cls.DEFAULT_TEST_SIZE,
            'random_state': cls.RANDOM_STATE,
            'max_models': cls.MAX_MODELS_TO_TRAIN
        }
    
    @classmethod
    def get_file_config(cls) -> Dict[str, Any]:
        """Get file handling configuration"""
        return {
            'max_content_length': cls.MAX_CONTENT_LENGTH,
            'allowed_extensions': cls.ALLOWED_EXTENSIONS,
            'upload_folder': cls.UPLOAD_FOLDER,
            'models_folder': cls.MODELS_FOLDER,
            'static_folder': cls.STATIC_FOLDER
        }
    
    @classmethod
    def validate_config(cls) -> bool:
        """Validate configuration settings"""
        try:
            # Check required directories
            for folder in [cls.UPLOAD_FOLDER, cls.MODELS_FOLDER, cls.STATIC_FOLDER]:
                os.makedirs(folder, exist_ok=True)
            
            # Validate numeric settings
            assert 0 < cls.DEFAULT_TEST_SIZE < 1, "TEST_SIZE must be between 0 and 1"
            assert cls.MAX_CONTENT_LENGTH > 0, "MAX_CONTENT_LENGTH must be positive"
            assert cls.PORT > 0, "PORT must be positive"
            assert cls.WORKERS > 0, "WORKERS must be positive"
            
            return True
        except Exception as e:
            print(f"Configuration validation failed: {e}")
            return False

# Development Configuration
class DevelopmentConfig(Config):
    DEBUG = True
    FLASK_ENV = 'development'

# Production Configuration
class ProductionConfig(Config):
    DEBUG = False
    FLASK_ENV = 'production'

# Testing Configuration
class TestingConfig(Config):
    TESTING = True
    DEBUG = True
    UPLOAD_FOLDER = 'test_uploads'
    MODELS_FOLDER = 'test_models'

# Configuration dictionary
config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'testing': TestingConfig,
    'default': DevelopmentConfig
}
