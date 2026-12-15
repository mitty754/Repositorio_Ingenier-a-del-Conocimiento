@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if exist ".venv\Scripts\python.exe" goto install
py -3.12 -m venv .venv 2>nul
if not errorlevel 1 goto install
py -3.11 -m venv .venv 2>nul
if not errorlevel 1 goto install
py -3.10 -m venv .venv 2>nul
if not errorlevel 1 goto install
python -c "import sys;sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" 2>nul
if errorlevel 1 goto missing
python -m venv .venv
if errorlevel 1 goto fail
:install
if exist ".venv\instalado.ok" goto run
 echo Instalando dependencias...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
 echo OK > ".venv\instalado.ok"
:run
".venv\Scripts\python.exe" app.py %*
if errorlevel 1 goto fail
exit /b 0
:missing
 echo Instala Python 3.12 de https://www.python.org/downloads/ y vuelve a iniciar.
 pause
 exit /b 1
:fail
 echo Ocurrio un error. Revisa los mensajes anteriores y tu conexion a internet.
 pause
 exit /b 1
