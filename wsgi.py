"""WSGI entry point for deployment (Render / Railway / any gunicorn host).

CareerLens uses the app factory in careerlens/app.py, so gunicorn
needs a module-level ``app`` object. Run with:
    gunicorn wsgi:app --bind 0.0.0.0:$PORT
"""
from careerlens.app import create_app

app = create_app()
