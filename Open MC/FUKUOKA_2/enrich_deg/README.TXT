qui si lancia run max che seleziona con indice un valore di k_max dalla cartella ../k_max
per quel valore parte una ricerca delle configurazioni radiali di arricchiemnto che matchano k_max entro 15 pcm

per farlo usa un processo ad arricchimento radiale in cui arr int è quello del primo anello libero mentre arr ext è quello del anello 13
da lì simula le diverse configurazioni mappando arr_ext da 1 a 10 a passi di 1%
e matchando arr int.
prima simula arr int 0 e 100 % e vede se k sta li in mezzo altrimenti esce dal ciclo 
poi simula con regressione lineare il valore di k 
poi usa interpolazione LOGARITMICA nel piano arr_int - k
perchè logaritmica? boh, ma il modello descrive bene il trand e la previsione converge in poci passi

mi sono accorto essere più efficiente di una bisezione cieca

quindi tutte le simulazioni salvate in result auto e poi in final troviamo i valori finali di arricchimento che matcahno entro 15 pcm k_max
a questo punto si entra in power e si lancia run_pot

il quale simula il valore della potenza per ognuna delle configurazioni di arrichimento radiale ed estrae anche numerosi tally interessanti

finito run pot si passa ad analisi, il quale va ancora sistemato per la lettura e il plot corretto dei risultati
e deve plottare anche tutti i tally estratti per vederci qualcosa di interessante

c'è anche da plottare phi* dal rapporto di k_eff e k_s