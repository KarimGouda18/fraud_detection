# Fraud Detection Behaviour Analysis: Individuazione di discriminazioni nei sistemi di sicurezza antifrode

## Introduzione
L'esposizione di dati personali sempre più elevata sul web introduce la necessità, per i provider di servizi ed istituzioni, di introdurre misure di controllo per rilevare la presenza di attori malevoli e fraudolenti, che potrebbero mettere in grave pericolo gli utenti. La maggior parte di questi sistemi di sicurezza, tuttavia, si basa su pattern che prevedono l'uso standard del computer, focalizzandosi principalmente sul posizionamento visivo del puntatore del mouse.

Se questo sistema è efficace per la maggior parte degli scenari, per gli utenti che non fanno largo uso del mouse, o che hanno tempi di reazione molto variabili — tra questi posso menzionare gli utenti che fanno uso di lettori di schermo (Screen Reader) — un algoritmo di questo tipo potrebbe creare seri problemi all'esperienza utente. Questo risultato è definibile come **"discriminazione algoritmica"**.

Lo scopo del presente progetto è validare la veridicità di questa ipotesi, tratta dalla mia esperienza personale negli ultimi anni, analizzando un set di dati di traffico web reale e provando a simulare un algoritmo antifrode mediante un modello di classificazione.

## Workflow
1. Analisi preliminare: Studio del dataset e decodifica dei comportamenti fraudolenti rappresentati nei campioni.
2. Profilazione utente: Identificazione degli utenti compatibili con l'uso di Screen Reader (Low Mouse / High Keyboard).
3. Simulazione statistica: Analisi manuale con threshold fittizio per stabilire le probabilità di discriminazione sui dati grezzi.
4. Pre-processing: Pulizia del set di dati e Feature Selection.
5. Addestramento: Training del modello di classificazione.
6. Audit: Simulazione di un sistema antifrode automatizzato usando tale modello.

## Strumenti utilizzati
- **Python:** Pandas, NumPy, Scikit-learn.

## Risultati

### Blocco 1: Analisi Preliminare
Durante le analisi preliminari, è stato necessario profilare il pattern target: utenti che muovono poco il mouse ed usano molto la tastiera, caratteristica che può indicare un possibile uso di Screen Reader. Ho prelevato un campione ristretto (il 20% con valori mouse più bassi) per simulare il caso limite.

La simulazione manuale ha individuato una differenza dell'**1.86%** nel tasso di frode presunta tra gli utenti profilati come "Screen Reader" (26.31%) e gli utenti standard (24.45%). Sebbene la differenza sia minima sui dati grezzi, l'ipotesi è che un sistema automatizzato possa amplificare questo segnale.

### Blocco 2: La Simulazione (Audit)
Per simulare un sistema antifrode ad alta sensibilità ho usato un classificatore **Random Forest** (100 stimatori). Questo modello permette di valutare la *Feature Importance*, fondamentale per comprendere quali aspetti l'algoritmo seleziona per le decisioni.
Per simulare uno scenario di sicurezza estremo, ho impostato una soglia di decisione severa (**30%**) e addestrato il modello con bilanciamento delle classi (`class_weight='balanced'`).

Con questi parametri, i risultati sul Test Set (1000 utenti) sono stati critici:
- **Accuracy:** 65.6% (Il modello è operativo ma impreciso).
- **Falsi Positivi (Innocenti bloccati):** **150**
- **Veri Positivi (Frodi bloccate):** 63

**Interpretazione:** Per rilevare 63 frodi reali, l'algoritmo ha bloccato ingiustamente 150 utenti innocenti. Il 70% degli allarmi generati sono falsi positivi.

### Conclusione
Analizzando le variabili che hanno spinto l'algoritmo a prendere queste decisioni errate (Feature Importance), l'ipotesi iniziale è confermata. Le variabili con il peso decisionale maggiore sono state:
1. **`mouse_movement`** (Principale discriminante)
2. `time_since_last_click`
3. `click_duration`

Il sistema ha appreso autonomamente a penalizzare l'assenza di movimento del mouse, discriminando di fatto l'utenza con disabilità visiva o con altre limitazioni che non rispecchiano i pattern che possano definire un uso standard del computer.

## Fonti
- **Dataset:** [Kaggle - Fraud Detection Dataset](https://www.kaggle.com/datasets/ziya07/fraud-detection-dataset)

---
*Karim Gouda Said Hessan, Università di Bologna, Gennaio 2026*
