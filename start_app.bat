@echo off
setlocal
cd /d "%~dp0"

set "PY_EXE="
where python >nul 2>&1
if %errorlevel%==0 (
    for /f "delims=" %%i in ('where python') do (
        echo %%i | findstr /i "WindowsApps" >nul
        if errorlevel 1 (
            if not defined PY_EXE set "PY_EXE=%%i"
        )
    )
)

if not defined PY_EXE (
    if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
        set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    ) else if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" (
        set "PY_EXE=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    )
)

if not defined PY_EXE (
    echo [ERROR] Could not locate Python executable. Please install Python 3.11+ or add it to PATH.
    pause
    exit /b 1
)

echo Launching IMNID Maternal ^& Newborn Aggregate Studio...
"%PY_EXE%" app.py
pause
