@echo off
REM Build Windows .exe using PyInstaller. Activate your venv first.
REM Usage: venv\Scripts\activate && build_exe.bat
pyinstaller --noconfirm --onefile --add-data "templates;templates" --add-data "static;static" app_offline.py
echo Build finished. See dist\app_offline\app_offline.exe (or similar)
pause
