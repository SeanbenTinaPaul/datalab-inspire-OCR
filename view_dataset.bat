@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
title Chemical Hybrid RAG Dataset Viewer (Read-Only / Lock-Free)

REM Double-click to browse the chemical Hybrid RAG dataset in the DuckDB web UI.
REM Read-only & lock-free: loads glossary into memory and detaches immediately.
REM Optional CLI usage: view_dataset.bat --check  (print counts only, no web UI)

set "PY=%~dp0.venv\Scripts\python.exe"
set "SCRIPT=%~dp0scripts\review_dataset.py"

if not exist "%PY%" (
    echo [ERROR] Virtual environment Python not found: "%PY%"
    echo Create the project .venv on this rig before launching the viewer.
    pause
    exit /b 1
)

if /i "%~1"=="--check" goto :check

echo ========================================================================
echo  Chemical Hybrid RAG Dataset Viewer (Read-Only / Lock-Free)
echo  Tables/Views: chunks, extracted_chemicals, manifest, glossary.chem_glossary_analytics
echo  Web UI:       http://localhost:4213  (Press Ctrl+C to stop)
echo ========================================================================
"%PY%" "%SCRIPT%" --ui
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [Viewer exited with code %EXIT_CODE%]
)
pause
exit /b %EXIT_CODE%

:check
"%PY%" "%SCRIPT%"
exit /b %ERRORLEVEL%
