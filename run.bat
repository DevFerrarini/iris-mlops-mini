@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
    echo Python 3.10 ou superior nao foi encontrado no PATH.
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Criando o ambiente virtual...
    python -m venv .venv
    if errorlevel 1 exit /b 1
)

echo Instalando ou atualizando as dependencias...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 exit /b 1

echo Treinando o modelo Iris...
".venv\Scripts\python.exe" src\iris_ml\train.py
if errorlevel 1 exit /b 1

echo Modelo salvo em: models\iris_model.joblib
echo Metricas salvas em: reports\metrics.json

if /i "%~1"=="predict" (
    echo Predicao de exemplo: 5.1 3.5 1.4 0.2 cm
    ".venv\Scripts\python.exe" src\iris_ml\predict.py 5.1 3.5 1.4 0.2
    if errorlevel 1 exit /b 1
)

endlocal
