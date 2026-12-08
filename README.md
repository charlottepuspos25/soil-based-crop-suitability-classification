# Bunawan Soil-Based Crop Suitability Dashboard

Files: app.py, rules.py (documented suitability rules), generate_data.py, requirements.txt,
bunawan_soil_data.csv (SYNTHETIC demo data).

## Run locally
1. Install Python 3.10+ and open a terminal in this folder.
2. python -m venv .venv
   - Windows: .venv\Scripts\activate
   - Mac/Linux: source .venv/bin/activate
3. pip install -r requirements.txt
4. (Optional) python generate_data.py   # recreates the 300-row synthetic CSV
5. streamlit run app.py                 # opens http://localhost:8501

## Use your real data
Upload your CSV in the sidebar. Required columns (exact names):
barangay, soil_ph, nitrogen_level, phosphorus_level, potassium_level (Low/Medium/High; numeric values are
split into terciles), organic_matter_percent, soil_texture (Clay, Silty Clay, Clay Loam, Loam, Sandy Loam, Sandy),
drainage (Poor/Moderate/Good), flood_prone (Yes/No), crop_type (Rice, Corn, Banana, Coconut, Vegetables, Cacao).
Do NOT include suitability_level: the app creates it from the rules. Remove farmer names before using the file.
Or replace bunawan_soil_data.csv with your file (same name).

## Edit the suitability rules
The pH ranges, textures, drainage, flooding and organic-matter thresholds are in rules.py (RULES). They are
ASSUMED general guidance - have an agronomist / MAO technician confirm them before the defense.

## Deploy on Streamlit Community Cloud
1. Create a GitHub account and a new PUBLIC repository (e.g. bunawan-crop-suitability).
2. Upload app.py, rules.py, generate_data.py, requirements.txt, bunawan_soil_data.csv (synthetic only).
   Never push real records to a public repo - upload them through the sidebar at demo time.
3. Go to share.streamlit.io and sign in with GitHub.
4. Click "Create app" -> pick the repo, branch main, main file path app.py.
5. (Advanced settings) choose Python 3.11 -> Deploy and wait for the build.
6. Share the app URL.
