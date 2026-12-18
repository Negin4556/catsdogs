# 🐱🐶 Cats vs Dogs Classifier

A production-structured image classification project built with Python.

## Features
- Modular architecture separating configuration, data preprocessing, model inference, and CLI.
- Automated unit tests using `pytest`.
- Reproducible environment with pinned dependencies and clean `.gitignore`.

## Project Structure
```text
catsdogs/
├── src/
│   ├── __init__.py
│   ├── config.py        # Centralized paths and hyperparameters
│   ├── data.py          # Image loading & preprocessing
│   ├── model.py         # Classifier wrapper
│   └── predict.py       # CLI inference script
├── tests/
│   └── test_model.py    # Unit tests (pytest)
├── data/                # Dataset directory (ignored by git)
├── models/              # Saved model weights (ignored by git)
├── requirements.txt     # Project dependencies
├── pyproject.toml       # Project & pytest configuration
├── .gitignore
└── README.md
```

## Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Negin4556/catsdogs.git
   cd catsdogs
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   pip install -r requirements.txt
   ```

3. **Run tests:**
   ```bash
   pytest
   ```

4. **Run prediction on an image:**
   ```bash
   python -m src.predict --image path/to/image.jpg
   ```

## License
MIT License
