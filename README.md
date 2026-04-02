# Automatic ECG Arrhythmia Classification for Remote Cardiac Monitoring

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Progetto d'esame per il corso di **Virtual Systems in Healthcare / Sistemi Virtuali in Sanità**, Laurea Magistrale in Ingegneria Biomedica.

## 📋 Obiettivo del Progetto
Sviluppare un sistema di monitoraggio elettrocardiografico (ECG) automatico per supportare le **Virtual Wards** (ospedalizzazione domiciliare) e il **Telemonitoraggio Remoto**. Il sistema funge da "triage intelligente", filtrando migliaia di battiti ECG normali e allertando il team clinico centrale solo in presenza di anomalie (aritmie).

## 🚀 Caratteristiche Principali
*   **Dataset Clinico**: Utilizzo del database MIT-BIH Arrhythmia (via Kaggle).
*   **Gestione Sbilanciamento**: Implementazione di tecniche per gestire dati sbilanciati (17% aritmie vs 83% normali).
*   **Machine Learning**: Modello di classificazione binaria basato su **Random Forest** (ed esperimenti avanzati in XGBoost).
*   **Validazione Robusta**: Stratified Train-Test Split e metriche specifiche per la sanità (Recall, Specificity, AUC-ROC).

## 📊 Risultati Ottenuti
Il modello ha dimostrato prestazioni eccellenti nel rilevamento delle anomalie cardiache:
*   **Accuratezza**: ~98%
*   **Recall (Sensibilità)**: >85% (fondamentale per evitare falsi negativi in clinica)
*   **AUC-ROC**: Estremamente elevata, indicando un triage preciso tra falsi allarmi e diagnosi corrette.

## 📁 Struttura del Repository
*   : Script principale per l'analisi dei dati e il training del modello.
*   : Documentazione dettagliata sulle scelte ingegneristiche e biomedicali.
*   : Struttura per la presentazione d'esame (10 slide / 10 minuti).
*   : Grafici di output (Confusion Matrix, ROC Curve).

## 🛠️ Come Iniziare
1.  Clona il repository.
2.  Scarica il dataset [ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) da Kaggle.
3.  Posiziona  e  nella cartella principale.
4.  Installa i requisiti: `pip install pandas numpy matplotlib seaborn scikit-learn`
5.  Esegui lo script: `python progetto_ecg.py`

## 📝 Disclaimer
*Generative AI tools were used during this project as a support for code verification, language revision, and presentation structuring. Clinical reasoning and final implementation were carried out by the student.*

---
**Autore:** Emanuele Di Luzio
**Corso:** Sistemi Virtuali in Sanità (Virtual Systems in Healthcare)
