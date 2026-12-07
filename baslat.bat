@echo off
cd /d "%~dp0"
echo Iz baslatiliyor... Sunucu hazir olunca tarayici kendiliginden acilacak.
echo (Elle acmak icin: http://127.0.0.1:8000)
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 180;$i++){try{Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:8000/ | Out-Null; Start-Process 'http://127.0.0.1:8000'; break}catch{Start-Sleep -Seconds 1}}"
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
