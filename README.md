# ETAI_Project26-27
``` Group 23
Ariana Louro 20231683
Marta Romão 20231834
Matheus Burani 20231600 | 20260577
``


## Project structure
```
.
├── main.py                
├── config.yaml            
├── requirements.txt
├── src/
│   ├── data.py            
│   ├── preprocessing.py   
│   ├── model.py             
│   ├── evaluate.py         
│   └── results.py         
├── results/                
└── Project_data/
    ├── clients.csv
    ├── samples_submission.csv
    ├── test.csv
    ├── train.csv
    └── README.md            
```

## RUN

### macOS / Linux
```bash
python3 -m venv ETAIvenv                
source ETAIvenv/bin/activate             
pip install -r requirements.txt      
```

```bash
source ETAIvenv/bin/activate
python main.py
```

### Windows -- PowerShell
```powershell
python -m venv ETAIvenv                  
ETAIvenv\Scripts\activate               
pip install -r requirements.txt      
```

```powershell
ETAIvenv\Scripts\activate
python main.py
```

## Push to GitHub via Terminal

Standard workflow, from the project's root folder, with the venv active:
```bash
git add .
git commit -m "short description of what changed"
git push
```
## Pull
```git pull
``