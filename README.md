# 🌿 Paat Vaidhya (पात वैद्य)

A plant disease detection app for Nepali farmers. Take or upload a photo of a leaf, and the app tells you the most probable disease in Nepali, with symptoms and what to do next.

Built for the Hult Prize.

## How it works

1. A MobileNetV2 image classifier, trained on the PlantVillage dataset, predicts the disease from the leaf photo.
2. The predicted label is matched to a verified Nepali description in `diseases_ne.json`.
3. If a label is missing from the JSON, Gemini generates a short Nepali explanation, clearly marked as AI-generated (optional).
4. If the model's confidence is below 60%, the app asks for a clearer photo.

## Supported crops

Tomato, Potato, Corn (maize). You can change this in `train_colab.py` (the `CROPS` set).

## Project files

| File | Purpose |
|------|---------|
| `train_colab.py` | Training code, run in Google Colab |
| `app.py` | Streamlit web app |
| `style.css`, `.streamlit/config.toml` | Look and theme |
| `diseases_ne.json` | Nepali disease info (symptoms and actions) |
| `plant_model.keras` | Trained model (created in Colab) |
| `labels.json` | Class names (created in Colab) |
| `requirements.txt` | Python dependencies |

## Setup

### 1. Train the model (Google Colab)

1. Open Google Colab and choose Runtime → Change runtime type → T4 GPU.
2. Run `!pip install -q importlib_resources tensorflow-datasets`.
3. Copy each `CELL` block of `train_colab.py` into its own cell and run them in order.
4. Note the validation accuracy printed at the end.
5. Download `plant_model.keras` and `labels.json`.

### 2. Run the app (your computer)

1. Put all project files in one folder (including the two downloaded files).
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. (Optional) Set your Gemini API key from Google AI Studio.

   Windows PowerShell:
   ```
   $env:GEMINI_API_KEY="your-key"
   ```
   Mac/Linux:
   ```
   export GEMINI_API_KEY="your-key"
   ```
4. Start the app:
   ```
   python -m streamlit run app.py
   ```

## Adding diseases

Every key in `diseases_ne.json` must exactly match a class name in `labels.json`:

```json
"Tomato___Late_blight": {
  "name_ne": "...",
  "symptoms_ne": "...",
  "actions_ne": ["...", "..."]
}
```

## Known limitations

- PlantVillage images are taken in lab conditions. Accuracy on real field photos is lower, so test with real photos.
- The model only knows the crops it was trained on and will still guess on unknown plants.
- Nepali treatment advice must be reviewed by an agriculture technician before real use.
- This tool supports farmers and does not replace expert advice. Always consult a local agriculture service center before using any pesticide.

## Roadmap

- Add field photos from Nepal to improve accuracy
- Add a "not a leaf" check
- Add semantic search so farmers can ask questions in Nepali
- Telegram/Viber bot for low-connectivity users
- Offline mobile version

## Security

Never upload API keys or `.env` files to GitHub.
