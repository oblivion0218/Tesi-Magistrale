cosa dovrebbe fare questa cartella: 

- match_k :  prima di tutto matchare una configurazione di arricchiemnto radiale con il k_max estratto da reattore homogeneo al 5%
- k_simulation : poi simulare un pò di stati (10 credo?) tra HFP e CZP2 passando ovviamente per i 4 stati termodinamici e configurando il reattore come richiesto dal punto prima
- analisi in k_simulation : dalle simulazioni ri-estraggo k_max e lo confronto con il caso omogeneo per verifcare l'indipendenza dal k_auto per l'estrazione dei feedback (circolaità del sistema)
- analisi in k simulation : dalle stesse simulazioni estraggo alha doppler e moderatore 
- analisi in k simulation : dal punto in cui alpha diventa positivo trovo il limite di scurezza e trovo il corrispettivo bordo per i -2 pcm/K
- multi_power : lancio potenza e tally per ogni pitch nella configurazione HFP 