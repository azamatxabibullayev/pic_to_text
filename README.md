# Pic to Text

## About

A Python OCR tool that converts images (PNG, JPG, TIFF, BMP) from the `images` folder into text files in `results`, preserving paragraphs, indentation and punctuation. It uses Tesseract (Uzbek, Russian, English) via pytesseract and OpenCV, with EasyOCR as a fallback. Tesseract must be installed on the system; set `TESSERACT_CMD` if it is not on `PATH`.
