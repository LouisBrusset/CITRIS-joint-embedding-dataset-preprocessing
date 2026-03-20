<#
.SYNOPSIS
    Test management script for the project.

.DESCRIPTION
    Provides convenient commands for running tests and cleaning artifacts.

.EXAMPLE
    .\dev\test.ps1 run-all      # Run all tests
    .\dev\test.ps1 clean-all    # Clean pytest artifacts
    .\dev\test.ps1 help         # Show help
#>

param(
    [Parameter(Position = 0)]
    [string]$Command = "help"
)

function Show-Help {
    Write-Host "Test Management Script" -ForegroundColor Cyan
    Write-Host "=====================`n"
    Write-Host "Usage: .\dev\test.ps1 <command>`n"
    Write-Host "Commands:"
    Write-Host "  run-all                   Run all pytest tests with verbose output"
    Write-Host "  run-ads-b-filtering       Run ADS-B Filtering tests only"
    Write-Host "  run-audio-transcription   Run audio transcription tests only"
	Write-Host "  run-transcription-formating Run transcription formating tests only"
	Write-Host "  clean-all                 Clean pytest cache and artifacts"
    Write-Host "  help                      Show this help message`n"
    Write-Host "Examples:"
    Write-Host "  .\dev\test.ps1 run-all"
    Write-Host "  .\dev\test.ps1 run-ads-b-filtering"
    Write-Host "  .\dev\test.ps1 clean-all"
}

function Run-Tests-ADS-B-Filtering {
    Write-Host "Running ADS-B Filtering tests..." -ForegroundColor Green
    uv run pytest -v src/tests/test_ads_b_filtering/
}

function Run-Tests-Audio-Transcription {
    Write-Host "Running audio transcription tests..." -ForegroundColor Green
    uv run pytest -v src/tests/test_audio_transcription/
}

function Run-Tests-Transcription-Formating {
    Write-Host "Running transcription formating tests..." -ForegroundColor Green
    uv run pytest -v src/tests/test_transcription_formating/
}

function Clean-Tests-Artifacts {
    Write-Host "Cleaning pytest artifacts..." -ForegroundColor Green
    
    $patterns = @(
        "__pycache__",
        ".pytest_cache",
        "htmlcov",
        ".coverage"
    )
    
    foreach ($pattern in $patterns) {
        Get-ChildItem -Path . -Recurse -Name $pattern -Directory -ErrorAction SilentlyContinue | `
            ForEach-Object {
                $path = Join-Path (Get-Location) $_
                Write-Host "  Removing: $_"
                Remove-Item -Path $path -Recurse -Force -ErrorAction SilentlyContinue
            }
    }
    
    Get-ChildItem -Path . -Recurse -Name "*.pyc" -File -ErrorAction SilentlyContinue | `
        ForEach-Object {
            $path = Join-Path (Get-Location) $_
            Write-Host "  Removing: $_"
            Remove-Item -Path $path -Force -ErrorAction SilentlyContinue
        }
    
    Get-ChildItem -Path . -Recurse -Name ".coverage" -File -ErrorAction SilentlyContinue | `
        ForEach-Object {
            $path = Join-Path (Get-Location) $_
            Write-Host "  Removing: $_"
            Remove-Item -Path $path -Force -ErrorAction SilentlyContinue
        }
    
    # Generated text files from wav2vect tests
	Get-ChildItem -Path . -Recurse -Name "noise_profile.wav" -File -ErrorAction SilentlyContinue | `
        ForEach-Object {
            $path = Join-Path (Get-Location) $_
            Write-Host "  Removing: $_"
            Remove-Item -Path $path -Force -ErrorAction SilentlyContinue
        }
    
    Write-Host "Cleanup complete!" -ForegroundColor Green
}

# Execute command
switch ($Command.ToLower()) {
    "run-ads-b-filtering" { Run-Tests-ADS-B-Filtering }
    "run-audio-transcription" { Run-Tests-Audio-Transcription }
    "run-transcription-formating" { Run-Tests-Transcription-Formating }
    "run-all"       {
        Run-Tests-ADS-B-Filtering
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
        Run-Tests-Audio-Transcription
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
        Run-Tests-Transcription-Formating
    }
    "clean-all"     { Clean-Tests-Artifacts }
    "help"          { Show-Help }
    default { 
        Write-Host "Unknown command: $Command" -ForegroundColor Red
        Write-Host ""
        Show-Help
        exit 1
    }
}
