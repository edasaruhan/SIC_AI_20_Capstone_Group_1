# Working together

1. **Never push directly to `main`.** Create a branch: `git checkout -b feature/short-name`.
2. Commit small steps with clear messages (`Add OpenCelliD distance features`).
3. Run `pytest` before pushing.
4. Open a Pull Request; the other team member reviews and merges.
5. Never commit data files, `.env`, or model files (they are in `.gitignore`).
6. Change parameters in `configs/config.yaml`, not inside code.
