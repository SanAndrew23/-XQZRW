import os

class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev_key_32_chars_minimum_here_123")
    DATABASE_URI = "sqlite:///instance/sport.db"