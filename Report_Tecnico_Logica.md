# Progetto di Intelligenza Artificiale per Telediagnostica
*Progetto Esame – Ingegneria Biomedica*
**Automatic ECG Arrhythmia Classification for Remote Cardiac Monitoring**

---

## 1. Il Contesto Clinico: Virtual Wards e Telediagnostica
Con i sistemi sanitari sottoposti a pressioni storiche, l'ospedalizzazione domestica (*Virtual Ward*) e il monitoraggio remoto permettono di sgravare i reparti gestendo pazienti cardiopatici a domicilio, utilizzando *wearable devices* e trasmissioni ECG real-time (sistemi IoT).

Il problema che il Machine Learning è chiamato a risolvere in questo scenario non è solo predittivo, ma **operativo**: bisogna filtrare migliaia di battiti ECG normali al giorno in tempo reale, **diramando l'allarme solo alla clinica remota (o al team di telemedicina) in caso di anomalie cardiache**.

## 2. Il Dataset (MIT-BIH derivato su Kaggle)
Il dataset scelto per lo studio contiene circa 100.000 battiti estratti e normalizzati. 
Il problema principale - tipicamente ingegneristico-clinico - è lo **sbilanciamento di classe**:
L'83% del dataset formativo è composto da tracciati `Normali` e solo il 17% rappresenta alterazioni (battiti ectopici o fusioni).
Pertanto, un modello classificativo naive o lineare rischia il "*Classificatore di Maggioranza*": ipotizzando "Sano" su qualsiasi input otterrebbe un'accuratezza >80%, fallendo però l'intero paradigma medico (zero riconoscimento allarmi).

---

## 3. Guida Pratica: Come Eseguire il Progetto
Per riprodurre i risultati e generare i grafici per la presentazione, segui questi passi:

1. **Requisiti**: Assicurati di avere installato Python e le librerie necessarie (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`).
2. **Dataset**: I file `mitbih_train.csv` e `mitbih_test.csv` devono trovarsi nella stessa cartella dello script.
3. **Esecuzione**: Lancia lo script da terminale con il comando:
   ```bash
   python progetto_ecg.py
   ```
4. **Output**: Lo script stamperà a video le metriche (Accuracy, Precision, Recall) e salverà in automatico i grafici in formato `.png` nella cartella di lavoro.

## 4. L'Architettura del Software e Logica Applicata

Per costruire un sistema robusto, degno di una Magistrale, l'algoritmo non è basilare, ma presenta un livello spiccato di "Feature Handling".

### A. Preprocessing Avanzato: Algoritmo SMOTE
Invece di limitarci a variare i pesi dell'algoritmo matematico, la soluzione architetturale implementata utilizza **SMOTE (Synthetic Minority Over-sampling Technique)**.
- **Logica**: Lo SMOTE clona in maniera "sintetica ma statisticamente coerente" il rumore dei campioni appartenenti alla classe minoritaria (le Aritmie), iniettandole tra i propri vicini nello spazio matematico tramite interpolazione KNN.
- **Risultato**: Il dataset in addestramento risulta ora riequilibrato pariteticamente (`1:1`). Il modello può così estrarre "pattern" sani o aritmici senza avere *bias direzionali* verso i negativi.

### B. Validazione del Modello: Stratified 5-Fold Cross Validation
Per dimostrare alla comunità clinico-ingegneristica che il modello non sta casualmente imbroccando i risultati su un fortunato ritaglio (Train-Test Base), viene incorporata una Cross-Validation con _Stratificazione a 5 vie_.
- Il sistema "ruota" il campione di addestramento in 5 subset. Ogni subset funge una volta da esaminatore cieco su cui verificare la bontà dei pesi calcolati sugli altri 4. 
- *Perché Stratificata*: L'uso della `StratifiedKFold` anziché la classica garantisce che la metrica prodotta rispetti religiosamente l'identica distribuzione delle patologie nella clinica.

### C. La Scelta Algoritmica: Gradient Boosting (XGBoost)
Il modello prescelto è l'`XGBoost`, lo standard per la risoluzione tabellare ad alte performance ed alta penalità iterativa. 
- Al contrario delle Random Forest basate sul Bagging, l'XGBoost crea alberi in cascata (Boosting), in cui ogni nuovo albero apprende e riaggiusta **esclusivamente gli errori fatti dal modello che lo precede**. Risulta un "distillato di precisione" massimizzato alla perfezione su problemi medici complessi ma ricchi di righe (Dataset > 80k rows).

## 4. Analisi Clinica delle Metriche Orizzontali (Le Curve)
Le solite metriche (Accuracy) da sole tradiscono. Qui l'implementazione dimostra professionalità esportando curve esplicite:

#### Receiver Operating Characteristic (ROC Curve) e AUC
Rappresenta graficamente il rapporto tra due attori in competizione:
- I veri allarmi (True Positive Rate/Sensitivity): quante aritmie intercettiamo prima che il paziente si aggravi a casa sua.
- I falsi allarmi (False Positive Rate): quanti "bip" errati mandiamo alla centrale, gravando inutilmente tempo-medico.
*Un'AUC tendente a 1 certifica che il sistema è un triage eccellente e netto.*

#### Precision-Recall Curve (La prova Biomedica Suprema)
Ancora più critica della ROC nelle situazioni ad alto sbilanciamento. Mette in ascissa l'affiditabilità della previsione cardiaca vs la probabilità reale di scoprirla (Recall).

---

## 6. Interpretazione dei Risultati (Cosa mostrare alla Prof)
Eseguendo il codice, otterrai tre file fondamentali che costituiscono il cuore del progetto:

1. **`confusion_matrix.png`**: 
   - *Cosa rappresenta*: Il "conto" degli errori e dei successi. 
   - *Dove guardare*: La diagonale principale indica le predizioni corrette. In un sistema di Virtual Ward, vogliamo che il numero in basso a sinistra (Falsi Negativi - pazienti malati scambiati per sani) sia il più basso possibile.
   
2. **`roc_curve.png`**:
   - *Cosa rappresenta*: La capacità del modello di distinguere le classi al variare della soglia di decisione.
   - *Punto chiave*: Più la curva "spinge" verso l'angolo in alto a sinistra, più il sistema di telemonitoraggio è efficace. L'area AUC (Area Under Curve) è il voto finale: 1.0 è la perfezione.

3. **`Esempi Segnali ECG`** (mostrati a video):
   - *Cosa rappresenta*: La visualizzazione grezza del segnale. È fondamentale per dimostrare che il modello non lavora nel vuoto, ma su onde fisiologiche reali e riconoscibili.

---
> **Disclaimer (da inserire esplicitamente in slide finale):**
*L'attuale implementazione software e l'infrastruttura del testo, pur ideate e programmate logicamente dallo studente, si sono servite del supporto analitico di sistemi e tool IA Generativi moderni, come framework di drafting, verifica algoritmica e review codicistica dei componenti utilizzati.*
