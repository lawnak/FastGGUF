@echo off
rem Drag one or more .gguf files onto this file to start the web UI + OpenAI-compatible API.
rem Or run:  server.bat model.gguf [model2.gguf ...]
rem It asks whether to use the CPU or the graphics card; set FASTGGUF_GPU=auto, on or off to skip that.
setlocal
cd /d "%~dp0"
if "%~1"=="" (
  echo Drag one or more .gguf model files onto server.bat, or run: server.bat model.gguf
  pause
  exit /b 1
)
if "%PORT%"=="" set PORT=8080
rem open the browser as soon as the server answers (the device is chosen and the model has loaded)
start "" /min cmd /c "for /l %%i in (1,1,300) do (curl -s -o nul http://localhost:%PORT%/ && (start http://localhost:%PORT%/ & exit) || timeout /t 1 >nul)"
fastgguf.exe serve --device ask %* %PORT% 4096
pause
