# rembg-cutout-actions

Cloud background removal runner using `rembg` high-accuracy models (`birefnet-general`, `birefnet-massive`, `birefnet-general-lite`, `ben3`, `isnet-general-use`) on GitHub Actions (`ubuntu-latest`, 4 vCPU / 16 GB RAM).

## Usage
1. Put source images (`.jpg`, `.jpeg`, `.png`, `.webp`) inside `input/`.
2. Push to `main` and trigger **Run rembg cutout** from the **Actions** tab or via CLI:
   ```bash
   gh workflow run rembg-cutout.yml -f model=birefnet-general -f decontaminate=true
   ```
3. Download the `rembg-<model>` artifact containing PNG cutouts, `qa_preview.jpg`, and `metrics.json`.
