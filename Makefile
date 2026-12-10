PY := C:\vscode\.mlflow\Scripts\python.exe

.PHONY: setup pipeline ui test serve docker clean

setup:
	$(PY) -m pip install -r requirements.txt

pipeline:
	$(PY) -m dvc pull
	$(PY) -m dvc repro

ui:
	$(PY) -m mlflow ui --backend-store-uri sqlite:///mlruns.db

test:
	$(PY) -m pytest -v

serve:
	$(PY) -m uvicorn app.main:app --reload --port 8000

docker:
	docker build -t predictive-maintenance:latest .

clean:
	$(PY) -m dvc gc -w
