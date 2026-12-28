@echo off
cd /d "%~dp0"
.venv\Scripts\streamlit.exe run app.py --server.headless true --server.port 8501
