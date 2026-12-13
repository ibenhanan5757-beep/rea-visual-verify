# Contributing to `rea-visual-verify`

Contributions covering deterministic visual metrics, design-tree parsers, and synthetic test fixtures are welcome.

## Development Setup

```bash
git clone https://github.com/ibenhanan5757-beep/rea-visual-verify.git
cd rea-visual-verify
pip install -e .
python -m unittest discover -s tests -v
```

## Guidelines

1. **CPU-first execution:** Core pipelines must run on CPU-only hardware using `numpy`, `pillow`, and `scikit-image`, keeping OpenCV and ONNX Runtime optional.
2. **Zero copyrighted test assets:** All tests and examples must generate synthetic images or synthetic design-tree JSON dynamically in memory or temporary directories.
3. **Pull requests:** Ensure `python -m unittest discover -s tests -v` passes on both Linux and Windows runners before requesting review.
