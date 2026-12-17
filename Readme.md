# Project Tree

smart_factory_ml/
├── data/
│   ├── train_normal.csv
│   └── eval_scenarios.csv
└── generate_telemetry.py

# Dependencies

- python & numpy & pandas & scikit-learn joblib & streamlit
- command to install the packages : pip install numpy pandas scikit-learn joblib streamlit
- To check : pip show numpy pandas scikit-learn joblib streamlit

# origin of our dataset:
AI4I 2020 Predictive Maintenance Dataset (available on the UCI Machine Learning Repository and Kaggle)
The link : https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset



# commands to run the app:
*pour les 3 terminals
cd  C:\Users\Admin\Downloads\projet_reseau\ML_reseaux\smart_factory_ml
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.venv\Scripts\Activate
* pour chaque terminal
python receiver_api.py --host 0.0.0.0 --port 8080 --model one_class_svm
python live_sender.py --url http://127.0.0.1:8080/telemetry --interval 1.0
streamlit run dashboard.py