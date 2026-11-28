# Proiect Clasificarea-terenurilor-din-imagini-satelitare

Proiectul urmărește clasificarea automată a unei imagini satelitare în una dintre
cele 10 categorii de teren din EuroSAT. Se va implementa în Python/PyTorch o rețea
neuronală convoluțională (CNN) compactă, cu trei blocuri convoluționale. Modelul va
atribui o etichetă întregii imagini, fără segmentare sau detectarea obiectelor.
Pentru augmentarea generativă, se va antrena un autoencoder variațional
condițional (CVAE) exclusiv pe datele de antrenare. Imaginile sintetice vor fi verificate
vizual și adăugate acestui subset. Se va reantrena clasificatorul de la zero, cu aceeași
arhitectură, pentru a evalua dacă datele generate ajută recunoașterea terenurilor.

## Model, antrenare și evaluare

Modelul CNN este definit în `models/eurosat_cnn.py` și are trei blocuri convoluționale.
Fiecare bloc folosește convoluții 3×3 pentru extragerea caracteristicilor, BatchNorm
pentru stabilizarea activărilor, ReLU pentru neliniaritate, MaxPool 2×2 pentru reducerea
dimensiunilor și Dropout pentru regularizare. Pooling-ul adaptiv și clasificatorul liniar
produc scoruri pentru cele 10 clase.

Antrenarea și validarea se pornesc cu:

```bash
python3 scripts/train_classifier.py --data-dir datasets/eurosat/2750
```

Scriptul selectează automat CUDA, MPS sau CPU. La final evaluează checkpoint-ul cu cea
mai bună acuratețe pe validare pe setul de test și salvează acuratețea, F1-macro și
matricea de confuzie în `artifacts/training/results.json`. Graficele pierderii/acurateții
train/val și matricea de confuzie sunt salvate în `artifacts/training/plots/`.

Checkpoint-ul complet, salvat după fiecare epocă, include modelul, optimizer-ul,
scheduler-ul, epoca, istoricul și stările RNG. Pentru reluare:

```bash
python3 scripts/train_classifier.py --data-dir datasets/eurosat/2750 --resume
```

`--epochs` reprezintă numărul total de epoci dorit, inclusiv epocile deja rulate.
