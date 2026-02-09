.PHONY: install lint format test run docker-build docker-up clean help

# Default target
help:
	@echo "RAG Chatbot Base - Available commands:"
	@echo ""
	@echo "  install      Install dependencies and dev tools"
	@echo "  lint         Run linting checks (ruff, mypy)"
	@echo "  format       Format code with ruff"
	@echo "  test         Run tests with coverage"
	@echo "  run          Start development server"
	@echo "  docker-build Build Docker image"
	@echo "  docker-up    Start with docker-compose"
	@echo "  docker-down  Stop docker-compose"
	@echo "  clean        Remove cache and build files"
	@echo ""

install:
	pip install -r requirements.txt
	pip install ruff mypy pre-commit pytest pytest-asyncio pytest-cov httpx
	pre-commit install
	@echo "Installation complete!"

lint:
	ruff check src/
	ruff format --check src/
	mypy src/ --ignore-missing-imports

format:
	ruff check src/ --fix
	ruff format src/

test:
	pytest tests/ -v --cov=src --cov-report=term-missing

run:
	uvicorn src.main:app --reload --host 0.0.0.0 --port 8000

docker-build:
	docker build -t rag-chatbot-base .

docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .coverage htmlcov/ 2>/dev/null || true
	@echo "Cleaned!"
