.PHONY: install data report test lint app clean

install:
	pip install -e ".[app,dev]"

data:
	python -m abtest.data

report:
	python -m abtest.analysis

test:
	pytest -q

lint:
	ruff check src tests app
	ruff format --check src tests app

app:
	streamlit run app/streamlit_app.py

clean:
	rm -f data/*.csv
