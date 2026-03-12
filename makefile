UV ?= uv
PYTEST_TARGET ?= src/tests/test_ads_b_filtering

.PHONY: test test-all test-ads-b test-clean test-cov clean-test-artifacts

test: test-ads-b

test-all: test-ads-b

test-ads-b:
	$(UV) run python -m pytest $(PYTEST_TARGET) -v

test-clean:
	$(MAKE) clean-test-artifacts

test-cov:
	$(UV) run python -m pytest $(PYTEST_TARGET) -v --cache-clear --cov=src --cov-report=term-missing --cov-report=html

clean-test-artifacts:
	$(UV) run python -c "from pathlib import Path; import shutil; root = Path('.'); targets = [root / '.pytest_cache', root / 'htmlcov', root / '.coverage']; [shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True) for path in targets]; [shutil.rmtree(path, ignore_errors=True) for path in root.rglob('__pycache__') if 'src/tests' in path.as_posix()]"
