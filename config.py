import os


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-change-me")
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024          # 50 Mo max par upload
    ALLOWED_EXTENSIONS = {"csv", "xlsx", "xls", "arff"}
