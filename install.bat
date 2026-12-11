@echo off
setlocal
cd /d "%~dp0"
set SPACE_COMMIT=dfd4eb65e8ebf7eaa9be263d9937ddbee1666262

echo === 1/5 Python 3.11 y git ===
set PY=
set GIT=
call :findpy
if not defined PY (
  echo No hay Python 3.11: lo instalo con winget. Puede pedir permiso de administrador.
  winget install -e --id Python.Python.3.11 --accept-source-agreements --accept-package-agreements
  call :findpy
)
if not defined PY goto :nopython
%PY% -c "import sys; print('Python', sys.version)"

call :findgit
if not defined GIT (
  echo No hay git: lo instalo con winget. Puede pedir permiso de administrador.
  winget install -e --id Git.Git --accept-source-agreements --accept-package-agreements
  call :findgit
)
if not defined GIT goto :nogit
%GIT% --version

echo === 2/5 Codigo oficial del Space, sin archivos pesados ===
set GIT_LFS_SKIP_SMUDGE=1
if not exist vendor\magenta-rt-jam\magenta_rt %GIT% clone https://huggingface.co/spaces/magenta-community/magenta-rt-jam vendor\magenta-rt-jam || goto :fail
%GIT% -C vendor\magenta-rt-jam -c advice.detachedHead=false checkout %SPACE_COMMIT% || echo AVISO: no pude fijar el commit probado, sigo con el que hay.

echo === 3/5 Entorno virtual y dependencias ===
if not exist .venv\Scripts\python.exe %PY% -m venv .venv || goto :fail
.venv\Scripts\python -m pip install --upgrade pip || goto :fail
.venv\Scripts\python -m pip install -r requirements.txt || goto :fail
.venv\Scripts\python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 || goto :fail
rem torch.compile necesita Triton, que en Windows viene en el paquete triton-windows (3.2.x para torch 2.6)
.venv\Scripts\python -m pip install "triton-windows<3.3" || echo AVISO: no pude instalar triton-windows. Sin el, el modelo corre en modo lento y no llega a tiempo real.

echo === 4/5 GPU detectada ===
.venv\Scripts\python -m jamapp.sysinfo

echo === 5/5 Pesos del modelo ===
if "%HF_TOKEN%"=="" goto :notoken
.venv\Scripts\python -m jamapp.download_weights small || goto :fail
echo.
echo Instalacion completa. Medi tu equipo con benchmark.bat y despues abri la app con run.bat
pause
exit /b 0

:notoken
echo No hay HF_TOKEN, asi que no puedo bajar el modelo. Todo lo demas ya quedo instalado.
echo   1. Acepta los terminos en https://huggingface.co/google/magenta-realtime-2
echo   2. Crea un token de lectura en https://huggingface.co/settings/tokens
echo   3. En una terminal:  setx HF_TOKEN tu_token
echo   4. Abri una terminal nueva y volve a ejecutar install.bat
echo Mientras tanto podes probar audio y MIDI con:  run.bat --demo
pause
exit /b 0

:findpy
py -3.11 -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY=py -3.11" & exit /b 0
python -c "import sys; sys.exit(0 if sys.version_info[:2]==(3,11) else 1)" >nul 2>&1
if not errorlevel 1 set "PY=python" & exit /b 0
if exist "%LocalAppData%\Programs\Python\Python311\python.exe" set PY="%LocalAppData%\Programs\Python\Python311\python.exe" & exit /b 0
if exist "%ProgramFiles%\Python311\python.exe" set PY="%ProgramFiles%\Python311\python.exe" & exit /b 0
exit /b 0

:findgit
git --version >nul 2>&1
if not errorlevel 1 set "GIT=git" & exit /b 0
if exist "%ProgramFiles%\Git\cmd\git.exe" set GIT="%ProgramFiles%\Git\cmd\git.exe" & exit /b 0
exit /b 0

:nopython
echo No pude instalar Python 3.11 automaticamente. Instalalo a mano:
echo   1. Bajalo de https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
echo   2. En la primera pantalla marca "Add python.exe to PATH" y despues "Install Now".
echo   3. Abri una terminal nueva y volve a ejecutar install.bat
goto :fail

:nogit
echo No pude instalar git automaticamente. Bajalo de https://git-scm.com/download/win
echo y volve a ejecutar install.bat en una terminal nueva.

:fail
echo.
echo La instalacion se detuvo por el error de arriba.
pause
exit /b 1
