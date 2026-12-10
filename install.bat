@echo off
setlocal
cd /d "%~dp0"
set SPACE_COMMIT=dfd4eb65e8ebf7eaa9be263d9937ddbee1666262

echo === 1/5 Comprobando Python 3.11 y git ===
set PY=
py -3.11 -c "import sys" >nul 2>&1 && set PY=py -3.11
if not defined PY python -c "import sys; sys.exit(0 if sys.version_info[:2]==(3,11) else 1)" >nul 2>&1 && set PY=python
if not defined PY goto :nopython
%PY% -c "import sys; print('Python', sys.version)"
git --version || (echo Falta git: https://git-scm.com/download/win & goto :fail)

echo === 2/5 Codigo oficial del Space (sin archivos pesados) ===
if not exist vendor\magenta-rt-jam\magenta_rt (
  set GIT_LFS_SKIP_SMUDGE=1
  git clone https://huggingface.co/spaces/magenta-community/magenta-rt-jam vendor\magenta-rt-jam || goto :nopython
echo No encuentro Python 3.11 (tiene que ser la version 3.11, no otra).
echo   1. Bajalo de https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
echo   2. En la primera pantalla del instalador marca "Add python.exe to PATH" y despues "Install Now".
echo   3. Cerra esta ventana, abri una terminal nueva y volve a ejecutar install.bat

:fail
)
git -C vendor\magenta-rt-jam -c advice.detachedHead=false checkout %SPACE_COMMIT% || echo AVISO: no pude fijar el commit probado; sigo con el que hay.

echo === 3/5 Entorno virtual y dependencias ===
if not exist .venv %PY% -m venv .venv || goto :nopython
echo No encuentro Python 3.11 (tiene que ser la version 3.11, no otra).
echo   1. Bajalo de https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
echo   2. En la primera pantalla del instalador marca "Add python.exe to PATH" y despues "Install Now".
echo   3. Cerra esta ventana, abri una terminal nueva y volve a ejecutar install.bat

:fail
.venv\Scripts\python -m pip install --upgrade pip || goto :nopython
echo No encuentro Python 3.11 (tiene que ser la version 3.11, no otra).
echo   1. Bajalo de https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
echo   2. En la primera pantalla del instalador marca "Add python.exe to PATH" y despues "Install Now".
echo   3. Cerra esta ventana, abri una terminal nueva y volve a ejecutar install.bat

:fail
.venv\Scripts\python -m pip install -r requirements.txt || goto :nopython
echo No encuentro Python 3.11 (tiene que ser la version 3.11, no otra).
echo   1. Bajalo de https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
echo   2. En la primera pantalla del instalador marca "Add python.exe to PATH" y despues "Install Now".
echo   3. Cerra esta ventana, abri una terminal nueva y volve a ejecutar install.bat

:fail
.venv\Scripts\python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 || goto :nopython
echo No encuentro Python 3.11 (tiene que ser la version 3.11, no otra).
echo   1. Bajalo de https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
echo   2. En la primera pantalla del instalador marca "Add python.exe to PATH" y despues "Install Now".
echo   3. Cerra esta ventana, abri una terminal nueva y volve a ejecutar install.bat

:fail

echo === 4/5 GPU detectada ===
.venv\Scripts\python -m jamapp.sysinfo

echo === 5/5 Pesos del modelo ===
if "%HF_TOKEN%"=="" (
  echo No hay HF_TOKEN. Para bajar los pesos:
  echo   1. Acepta los terminos en https://huggingface.co/google/magenta-realtime-2
  echo   2. Crea un token de lectura en https://huggingface.co/settings/tokens
  echo   3. En una terminal:  setx HF_TOKEN tu_token
  echo   4. Abri una terminal nueva y volve a ejecutar install.bat
  echo Mientras tanto podes probar audio y MIDI con:  run.bat --demo
) else (
  .venv\Scripts\python -m jamapp.download_weights small || goto :nopython
echo No encuentro Python 3.11 (tiene que ser la version 3.11, no otra).
echo   1. Bajalo de https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
echo   2. En la primera pantalla del instalador marca "Add python.exe to PATH" y despues "Install Now".
echo   3. Cerra esta ventana, abri una terminal nueva y volve a ejecutar install.bat

:fail
  echo.
  echo Instalacion completa. Medi tu equipo con benchmark.bat y despues abri la app con run.bat
)
pause
exit /b 0

:nopython
echo No encuentro Python 3.11 (tiene que ser la version 3.11, no otra).
echo   1. Bajalo de https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
echo   2. En la primera pantalla del instalador marca "Add python.exe to PATH" y despues "Install Now".
echo   3. Cerra esta ventana, abri una terminal nueva y volve a ejecutar install.bat

:fail
echo.
echo La instalacion se detuvo por el error de arriba.
pause
exit /b 1
