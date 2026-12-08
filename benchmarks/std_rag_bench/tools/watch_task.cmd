@echo off
rem Run by the Windows scheduled task "SPTOPIC litreview watch" (weekly). Output goes to litreview\watch\task.log
cd /d "%~dp0.."
set PYTHONIOENCODING=utf-8
echo ==== %date% %time% ==== >> litreview\watch\task.log
".venv\Scripts\python.exe" -u tools\litreview.py watch >> litreview\watch\task.log 2>&1
set RC=%errorlevel%
echo exit=%RC% >> litreview\watch\task.log
exit /b %RC%
