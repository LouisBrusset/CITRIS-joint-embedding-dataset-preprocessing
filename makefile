# Makefile for Windows with make not available
# For Windows users: Use PowerShell scripts instead (dev/test.ps1)
# For Unix/Linux/Mac users: Use these targets

.PHONY: test-run-all test-run-ads-b-filtering test-run-audio-transcription test-run-transcription-formating test-clean-all help

help:
	@echo "Available targets:"
	@echo "  test-run-all       		    	Run all pytest tests with uv"
	@echo "  test-run-ads-b-filtering	    	Run tests for ADS-B Filtering"
	@echo "  test-run-audio-transcription		Run tests for audio transcription"
	@echo "  test-run-transcription-formating	Run tests for transcription formating"
	@echo "  test-clean-all     		    	Clean pytest cache and artifacts"

test-run-ads-b-filtering:
	@echo "Running ADS-B Filtering tests..."
	uv run pytest -v src/tests/test_ads_b_filtering/

test-run-audio-transcription:
	@echo "Running audio transcription tests..."
	uv run pytest -v src/tests/test_audio_transcription/

test-run-transcription-formating:
	@echo "Running transcription formating tests..."
	uv run pytest -v src/tests/test_transcription_formating/

test-run-all: test-run-ads-b-filtering test-run-audio-transcription test-run-transcription-formating

test-clean-all:
	@echo "Cleaning pytest artifacts..."
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name htmlcov -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name .coverage -delete 2>/dev/null || true
	@echo "Cleanup complete"
