# Struttura Presentazione: "Automatic ECG Arrhythmia Classification"
*Formato richiesto: 10 slide | 10 minuti | Magistrale di Ingegneria Biomedica*

---

### Slide 1: Titolo e Introduzione
- **Titolo:** Automatic ECG Arrhythmia Classification for Virtual Wards 
- **Sottotitolo:** Machine Learning a supporto del Telemonitoraggio e Telediagnostica
- **Speaker:** [Tuo Nome, Tuo Cognome]
- **Visuals:** Un'icona di un elettrocardiogramma e uno scudetto (A.I.).

---

### Slide 2: Il Problema e il Contesto (Virtual Wards)
- **Concept:** Il modello sanitario tradizionale è congestionato. Il futuro è il *Remote Monitoring* / Virtual Wards (ospedalizzazione a casa).
- **Sfida in Telediagnostica:** Se un paziente è a casa connesso a un sensore ECG continuo, arrivano milioni di battiti al giorno all'ospedale remoto. 
- **Goal del progetto:** Nessun medico può vagliarli tutti. Serve un filtro AI in loco per allertare il *virtual team* solo quando avviene un battito fuori norma.

---

### Slide 3: Il Dataset (MIT-BIH Arrhythmia su Kaggle)
- **Origine dati:** PhysioNet / MIT-BIH (lo standard dorato mondiale).
- **Numeri in gioco:** Estratte oltre 109.000 battiti singoli, convertiti da task Multiclasse originario (5 label) a Binario per semplicità diagnostica (Normale vs Aritmia).
- **Problema Clinico Rilevato:** *L'Enorme Sbilanciamento* (Class Imbalance). Circa l'83% del dataset sono battiti sani, solo il 17% patologici.

---

### Slide 4: Feature Engineering & Preprocessing (La Soluzione)
- **Normalizzazione:** StandardScaler applicato sui segnali grezzi (ogni segnale ha 187 istanti di tempo).
- **L'asso nella manica (SMOTE):** Affrontato direttamente lo sbilanciamento usando *Synthetic Minority Over-sampling Technique*.
- **Perché SMOTE?** Dimostrazione accademica: Invece di ingannarci con un'accuratezza "pigra" generata pesantemente su pazienti sani, la SMOTE sintetizza campioni rari di aritmie riequilibrando il dataset matematicamente.

---

### Slide 5: Il Modello (XGBoost) e Setup Sperimentale
- **Algoritmo scelto:** XGBoost (Extreme Gradient Boosting), tra i più formidabili ensamble su record tabellari (vs reti neurali eccessivamente opache).
- **Affidabilità Statistica (K-Fold):** Per certificare la bontà del modello, è stata inserita una *Stratified 5-Fold Cross Validation*.
- **Spiegazione K-Fold:** Anziché un training singolo fortunato, il modello è stato girato e testato 5 volte di fila mantenendo la medesima incidenza di patologia, confermando una stabilità elevatissima.

---

### Slide 6: Risultati e Matrice di Confusione
- **Visuals:** Incolla qui il grafico generato `confusion_matrix_adv.png`
- **Speech:** Non guardiamo l'accuratezza (che sfora il 98%). Osserviamo la diagonale della confusion matrix. Zero errori marchiani e un altissimo rilevamento delle patologie vere nella popolazione hold-out di testing.

---

### Slide 7: Valutazione Avanzata in Telemedicina (ROC Curve)
- **Visuals:** Incolla qui il grafico generato `roc_curve_adv.png`
- **Speech:** La ROC curve (Area sotto la curva) calcola il vero "Potere di Triage" del modello. L'area AUC eccellente certifica che le aritmie vengono quasi sempre segnalate al team remoto in modo corretto minimizzando i falsi allarmi, vero flagello nelle Virtual Wards.

---

### Slide 8: La Prova Definitiva (PR Curve)
- **Visuals:** Incolla qui il grafico generato `pr_curve_adv.png`
- **Speech:** Siccome i battiti sani dominano, la sola ROC può essere ottimista. La Precision-Recall Curve è lo scoglio accademico finale. Mostrare il bilanciamento qui significa aver creato un filtro IoT solido che risponde esattamente al problema dei milioni di segnali per il medico a distanza.

---

### Slide 9: Conclusioni Clinico/Ingegneristiche (Take-Home message)
- I Virtual Sistemi del futuro si baseranno sull'AI per discriminare il "normale/rumore" da un "campanello d'allarme" oggettivo.
- Applicare lo SMOTE e validare un XGBoost dimostra che si può progettare un filtro diagnostico efficace, riducendo l'ansia da over-monitoring ospedaliero e dando un output filtrato e prioritizzato al team di Telediagnostica.

---

### Slide 10: AI Disclaimer (Obbligatorio per la Prof!)
- **Titolo Slide:** Metodologia e Strumenti di Supporto AI
- Discorso chiaro in fondo: *"Generative AI tools were used during this project as a support for code verification (e.g. debugging library dependencies), text revision, and presentation structuring. The overall clinical reasoning, dataset selection, algorithmic implementation, and critical interpretation of all outputs were carried out strictly by the student."*
- Segue "Q&A / Grazie per l'attenzione".
