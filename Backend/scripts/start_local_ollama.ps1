param(
    [string]$Executable = "ollama",
    [string]$ModelsDirectory = (Join-Path $PSScriptRoot "..\..\scratch\ollama-models")
)

# Foreground launcher for an already installed runtime. Does not install or pull models.
$ErrorActionPreference = "Stop"
$env:OLLAMA_HOST = "127.0.0.1:11434"
$env:OLLAMA_NO_CLOUD = "1"
$env:OLLAMA_NUM_PARALLEL = "1"
$env:OLLAMA_MAX_LOADED_MODELS = "1"
$env:OLLAMA_CONTEXT_LENGTH = "4096"
$env:OLLAMA_MODELS = [System.IO.Path]::GetFullPath($ModelsDirectory)
& $Executable serve
exit $LASTEXITCODE
