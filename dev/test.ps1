param(
	[string]$PytestTarget = "src/tests/test_ads_b_filtering",
	[switch]$Coverage,
	[switch]$Clean,
	[switch]$CleanOnly
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$UvCommand = Get-Command uv -ErrorAction SilentlyContinue

function Remove-TestArtifacts {
	$Targets = @(
		(Join-Path $RepoRoot ".pytest_cache"),
		(Join-Path $RepoRoot "htmlcov"),
		(Join-Path $RepoRoot ".coverage")
	)

	foreach ($Target in $Targets) {
		if (Test-Path $Target) {
			Remove-Item -Path $Target -Recurse -Force
		}
	}

	Get-ChildItem -Path (Join-Path $RepoRoot "src\tests") -Directory -Recurse -Filter "__pycache__" -ErrorAction SilentlyContinue |
		ForEach-Object {
			Remove-Item -Path $_.FullName -Recurse -Force
		}
}

Push-Location $RepoRoot
try {
	if (-not $UvCommand) {
		throw "uv n'a pas ete trouve dans le PATH."
	}

	if ($Clean -or $CleanOnly) {
		Remove-TestArtifacts
	}

	if (-not $CleanOnly) {
		$PytestArgs = @("run", "python", "-m", "pytest", $PytestTarget, "-v")

		if ($Coverage) {
			$PytestArgs += @("--cache-clear", "--cov=src", "--cov-report=term-missing", "--cov-report=html")
		}

		& $UvCommand.Source @PytestArgs
	}
}
finally {
	Pop-Location
}
