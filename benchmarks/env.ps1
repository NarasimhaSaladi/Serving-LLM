# Dot-source from the checkout root. Settings apply only to this shell.
$env:UV_CACHE_DIR = 'E:\uv-cache'
$env:HF_HOME = 'E:\hf-cache'
$env:TMP = $env:TEMP = (New-Item -Force -ItemType Directory .\models\work).FullName
$env:CUDA_CACHE_PATH = "$env:TEMP\cuda"
$env:USERPROFILE = (Resolve-Path .\models).Path
$env:FORGE_NUM_THREADS = $env:OMP_NUM_THREADS = '4'
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
$flat = "$env:USERPROFILE\.cache\huggingface\models_flat"
