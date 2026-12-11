# Metodi statistici usati (base per la relazione)

Spiegazione breve dei test effettivamente usati nella pipeline. Dettagli su file e colonne in
[SCHEMA.md](SCHEMA.md).

## Prima dei modelli (solo sui mesi fino a `TRAIN_END`)

**ADF (Augmented Dickey–Fuller).** Ipotesi nulla: la serie ha una radice unitaria (non è
stazionaria).
Δy_t = α + γ·y_{t−1} + Σ δ_i·Δy_{t−i} + ε_t, H0: γ = 0. La statistica segue la distribuzione di
Dickey–Fuller. Serve perché regressioni tra serie non stazionarie danno relazioni spurie. Con
break strutturali tende a non rifiutare (Perron).

**KPSS.** Ipotesi invertite: H0 = la serie è stazionaria. Regola usata: stazionaria se l'ADF
rifiuta **e** il KPSS non rifiuta; altrimenti si differenzia (al massimo 2 volte, i target al
massimo 1).

**Cross-correlazione con pre-whitening.** CCF(k) = corr(x_{t−k}, y_t) dice a quale ritardo una
feature è legata al target. Le serie autocorrelate danno picchi spuri: si stima un modello AR su
x, si applica lo stesso filtro a y e si calcola la CCF dei residui. Banda ≈ ±1,96/√n.

**Granger.** x "Granger-causa" y se il passato di x migliora la previsione di y oltre al passato
di y. F-test tra modello ristretto (lag di y) e completo (+ lag di x), H0: coefficienti di x = 0.
Misura capacità predittiva, non causalità vera.

## Dopo i modelli (sulle 40 previsioni rolling, h = 1)

**MAE, RMSE, MASE.** Errori sulla quota in livello (punti percentuali). MASE = MAE / MAE del
seasonal naive sugli stessi mesi: < 1 = meglio del riferimento.

**Diebold–Mariano con correzione HLN.** Confronta due modelli **non annidati** (ogni modello
contro il seasonal naive). d_t = e_ref,t² − e_mod,t², H0: E[d_t] = 0, DM = d̄ / √(V̂/T) con V̂
robusta all'autocorrelazione. La correzione di Harvey–Leybourne–Newbold riscala la statistica e
usa la t di Student invece della normale: con poche previsioni (40) il DM semplice rifiuta troppo
spesso. Test a una coda: DM > 0 = il modello sbaglia meno.

**Clark–West.** Per modelli **annidati** (A contro A+X, B−X contro B). Il modello più grande
stima parametri in più, che aggiungono rumore anche se la feature è utile: il DM lo
penalizzerebbe. Clark–West aggiunge al differenziale il termine (f_piccolo − f_grande)², che
corregge questo svantaggio. Test a una coda: statistica > 0 = la feature migliora la previsione.

**Correzione per test multipli: Benjamini–Hochberg.** Con 21 test al 5% ci si aspetta circa un
falso positivo per caso. BH ordina i p-value e tiene quelli con p_(k) ≤ k·α/m: controlla la
**quota attesa di falsi positivi** tra le scoperte (FDR). È meno severo di Bonferroni/Holm, che
controllano la probabilità anche di un solo falso positivo e con 40 previsioni non lascerebbero
passare nulla. Si applica sia ai pre-test sia a `selection_<modello>.csv`.

## Idee non ancora fatte (se c'è tempo)

- Errori nei mesi di cambio incentivo riportati a parte (DE: 2023-01, 2024-01, 2026-01).
- Ljung–Box sui residui della regressione: verifica che non resti struttura nei residui.
- Il test finale (2025-11 → 2026-10) contiene il nuovo bonus tedesco (annunciato 2025-10, attivo
  2026-01): buon banco di prova per le dummy degli incentivi.
- Mistral: possibile contaminazione (può aver letto le quote reali in addestramento); il prompt è
  anonimo (niente paese, nomi o anni) per ridurla.
