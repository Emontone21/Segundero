@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Primero ejecuta install.bat & pause & exit /b 1)
.venv\Scripts\python -m jamapp %*
if errorlevel 1 pause
