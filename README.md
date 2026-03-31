UIDAI Analytics Hub

AI-assisted Analytics & Decision Support Platform
(UIDAI National Hackathon 2026)

📌 Overview

UIDAI Analytics Hub is an AI-assisted analytics and decision-support platform developed as part of the UIDAI National Hackathon 2026.
The system provides data-driven insights on enrollment patterns, biometric update success, fraud-risk indicators, and operational bottlenecks using aggregated, non-identifiable data.

The platform is designed to support policy planning, operational optimization, and risk monitoring without exposing any personal or biometric information.

🚀 Key Capabilities

State-wise and district-wise enrollment analytics

Age-group-based demographic insights

ML-assisted fraud-risk detection at PIN-code level

Enrollment center placement recommendations

Processing time (TAT) bottleneck analysis

Data-quality scoring and standardization

🧠 AI / ML Approach

Isolation Forest (Unsupervised Learning)
Used to detect anomalous enrollment patterns at aggregated PIN-code level.

Explainable Risk Scoring
Fraud-risk scores are derived from enrollment volume distributions and age-segment dominance.

Deterministic Outputs
All insights are reproducible and fully derived from CSV inputs (no random generation).

⚠️ ML outputs are decision-support indicators, not automated decisions.

🛠 Tech Stack

Backend: FastAPI, Python

Data Processing: Pandas, NumPy

Machine Learning: Scikit-learn (Isolation Forest)

Server: Uvicorn

Frontend: React (separate module)

📂 Project Structure
UIDAI-Analytics-Hub/
│
├── backend/
│   ├── main.py
│   ├── data_cleaner.py
│   ├── ml_models.py
│   ├── requirements.txt
│   └── data/
│       ├── enrollment_sample.csv
│       ├── biometric_sample.csv
│       ├── demographic_sample.csv
│       └── README.md
│
└── frontend/

📊 Data Policy & Safety

All datasets used in this repository are fully synthetic

No Aadhaar numbers, biometric images, or personal identifiers are stored

Data is aggregated at state, district, and PIN-code level

This repository is safe for public sharing

⚙️ Setup Instructions

Rename _sample.csv to .csv when running locally 

git clone https://github.com/<your-username>/UIDAI-Analytics-Hub.git
cd UIDAI-Analytics-Hub/backend

pip install -r requirements.txt
uvicorn main:app --reload


API will be available at:

http://localhost:8000

👥 Team & Contributions

This project was developed as a team submission for the UIDAI National Hackathon.

DAYA – Backend architecture, data engineering, ML analytics

Sravanthi - UI/UX development,Frontend Development.

Team Members – Frontend development, integration, visualization

Team members may fork this repository to showcase individual contributions.

📄 Disclaimer

This project is created solely for hackathon and academic demonstration purposes.
It does not represent any official UIDAI system or production deployment.
