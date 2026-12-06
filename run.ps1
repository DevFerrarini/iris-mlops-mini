param(
    [switch]$Predict
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = $PSScriptRoot
$BasePythonCommand = Get-Command python -ErrorAction SilentlyContinue

if (-not $BasePythonCommand) {
    throw 'Python não foi encontrado. Instale Python 3.10 ou superior e tente novamente.'
}

$BasePython = $BasePythonCommand.Source
& $BasePython -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"
if ($LASTEXITCODE -ne 0) {
    throw 'Este projeto requer Python 3.10 ou superior.'
}

$VenvPython = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $VenvPython)) {
    Write-Host 'Criando o ambiente virtual...'
    & $BasePython -m venv (Join-Path $ProjectRoot '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Não foi possível criar o ambiente virtual.' }
}

Write-Host 'Instalando ou atualizando as dependências...'
& $VenvPython -m pip install --disable-pip-version-check -r (Join-Path $ProjectRoot 'requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'A instalação das dependências falhou.' }

Write-Host 'Treinando o modelo Iris...'
& $VenvPython (Join-Path $ProjectRoot 'src\iris_ml\train.py')
if ($LASTEXITCODE -ne 0) { throw 'O treinamento falhou.' }

Write-Host "Modelo salvo em: $(Join-Path $ProjectRoot 'models\iris_model.joblib')"
Write-Host "Métricas salvas em: $(Join-Path $ProjectRoot 'reports\metrics.json')"

if ($Predict) {
    Write-Host 'Predição de exemplo (5.1, 3.5, 1.4, 0.2 cm):'
    & $VenvPython (Join-Path $ProjectRoot 'src\iris_ml\predict.py') 5.1 3.5 1.4 0.2
    if ($LASTEXITCODE -ne 0) { throw 'A predição falhou.' }
}
