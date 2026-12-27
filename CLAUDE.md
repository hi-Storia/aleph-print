# alephprint — dalla cattura Aleph al modello stampabile in 3D

## Scopo

Trasformare una cattura Aleph (`mesh.glb` fotogrammetrico di Google Earth + `map.osm`) in un modello urbano stampabile in 3D con FDM: edifici geometricamente regolari, terreno con base piana, elementi storici leggibili, file STL chiusi. Il contesto d'uso è didattico (progetto Hi-Storia, stampa in classe): chi lo usa non è uno sviluppatore. Le texture non interessano.

Tutto è locale e deterministico: nessun servizio esterno, nessun modello di IA nel calcolo.

Deve valere in qualsiasi luogo della Terra: nel codice non ci sono nomi, coordinate o identificativi di luoghi, e una regola nuova si prova su catture di posti diversi (vedi "Prove nel mondo"), non solo su quella che l'ha fatta nascere.

## Direzione

- **Standalone**: deve funzionare per chi non ha Blender, bash o Python installati. Blender non è una dipendenza e non deve tornarlo.
- **Plugin di Aleph**: fatto. Il sistema di plugin sta nel ramo `plugins` del fork https://github.com/colarelli/Aleph (clone in `D:\pyforge\Aleph`, guida in `docs/plugins.md`); la richiesta di pull al progetto originale la fa l'utente a mano. Il collegamento è l'entry point `alephgeo.plugins` di `pyproject.toml`, che porta a `plugin.py`: da lì Aleph ricava il comando `alephgeo print CATTURA` e la schermata "3D print" della dashboard. Il resto del pacchetto non importa Aleph.
- **Eseguibile**: fatto con PyInstaller in modalità cartella (vedi "Eseguibile"). Manca un installatore o uno zip da distribuire.

## Origine

Il pacchetto è il porting del percorso di stampa degli script sperimentali in `D:\pyforge\Aleph\captures\aleph-20261113T111232Z-bujaw6_d\recon\` (ignorati da git, lasciati intatti come riferimento). Là restano l'esperimento su un singolo edificio, i render con Blender, le immagini di debug e la storia del metodo: `recon/REPORT.md` e `recon/docs/DEVELOPMENT_STATE.md` (decisioni, esperimenti falliti, limiti).

Il porting era stato verificato su quella cattura: cache e piano di stampa uguali a quelli di `recon/out/`, STL identici byte per byte a quelli di `fuse_tiles.py`. Da allora gli edifici si ricostruiscono in un altro modo (vedi "Edifici"): le cache restano uguali, piano e STL no.

## Uso

Ambiente: il venv `recon/.venv` della cattura qui sopra (Python 3.13, numpy, scipy, shapely, pillow, manifold3d, più pyinstaller), dove il pacchetto è installato in modalità modificabile. Lo è anche, con Aleph, in `D:\pyforge\Aleph\.venv` (Python 3.12): lì si prova come plugin, e le modifiche ai sorgenti valgono subito. Il progetto non ha ancora un venv proprio.

```powershell
alephprint.exe                                        # interfaccia web locale (anche con doppio clic)
alephprint.exe CATTURA --ui                           # interfaccia già aperta su una cattura
alephprint.exe CATTURA --width-mm 640 --nozzle 0.4    # riga di comando
alephgeo print CATTURA --width-mm 640 --nozzle 0.4    # come plugin, con i due pacchetti nello stesso ambiente
```

## Eseguibile

Da `D:\pyforge\aleph-print`, con il Python del venv:

```powershell
python -m PyInstaller --noconfirm --clean --name alephprint --onedir --console --add-data "alephprint/ui.html;alephprint" --add-data "alephprint/viewer.js;alephprint" --exclude-module matplotlib --exclude-module PyInstaller launcher.py
```

Il risultato è la cartella `dist\alephprint\` (circa 146 MB): si distribuisce intera, `alephprint.exe` non funziona senza `_internal\`. `build\`, `dist\` e `alephprint.spec` sono prodotti della costruzione. La finestra di console resta volutamente: mostra l'indirizzo e chiuderla è il modo di uscire.

Tre punti del codice esistono per l'eseguibile e vanno riprovati a ogni costruzione: `multiprocessing.freeze_support()` in `__main__` (il calcolo dell'interfaccia è un processo figlio), `--pick-folder` (la finestra di scelta cartella rilancia l'eseguibile stesso), `ui.html` e `viewer.js` come dati accanto a `ui.py`.

I risultati vanno in `CATTURA/print/`: cache della cattura (`scene.npz`, `rasters.npz`, `extras.json`, `terrain.npz`, `structures.npz`, con in `rules.txt` il numero delle regole che le hanno fatte) e una cartella `print_<tag>/` per combinazione di parametri (`plan.json`, `fields.npz`, `build.json`, STL). Il plugin aggiunge `preview.html` accanto agli STL e Aleph scrive `print/result.json`. L'anteprima è il primo file del risultato: per questo la dashboard la mostra al posto della mappa. I file della cattura non vengono mai modificati.

## Architettura

Un solo punto d'ingresso: `alephprint.build(capture, Params, out, log, progress)`. CLI, interfaccia e plugin chiamano quello.

| File | Responsabilità |
|---|---|
| `__init__.py` | `build`: prepara le cache, pianifica, fonde; `closed`: quando un pezzo è un solido chiuso |
| `params.py` | i parametri: `Options` (scelte dell'utente) e `Params` (più `only`), con i controlli |
| `plugin.py`, `preview.html` | il plugin di Aleph e la pagina di anteprima che allega agli STL |
| `__main__.py` | riga di comando, generata dai campi di `Params`; `--ui`; `--pick-folder` (processo ausiliario dell'interfaccia) |
| `capture.py` | lettura GLB/OSM, sistema di coordinate, contorno dell'area catturata; che cosa di OSM sta in piedi come un edificio (`stands`, `TALL`, `footprints`) |
| `scene.py` | cache che dipendono solo dalla cattura: mesh saldata, raster di quote e verde; `RULES`, da cambiare quando una cache uscirebbe diversa, perché quelle già fatte si rifacciano; `Grid` e `Scene`, che le leggono: quote in un punto, celle e triangoli attorno a un poligono |
| `terrain.py` | il terreno: dove si cammina sulla mesh (`walked`) e il telo che unisce i pezzi sotto edifici e alberi; `LOWEST`, l'altezza da cui qualcosa sta in piedi |
| `water.py` | terreno e acqua (`ground`, in cache): specchi d'acqua in piano divisi da dighe e chiuse, rive, moli |
| `buildings.py` | gli edifici come prismi sotto piani: contorni di OSM portati sulla mesh, tetto, torri e balconi di ognuno, e quelli che stanno su un ponte (`on_deck`); poi le strutture che OSM non ha, se si dimostrano edifici |
| `roof.py` | il tetto su un contorno: piani misurati, linee che lo dividono, parti |
| `towers.py` | cupole, guglie e torri: i corpi attorno a un asse verticale, letti a fette nella mesh |
| `facade.py` | i balconi, dove si ripetono in righe e colonne |
| `unroll.py` | la mesh con i suoi colori come punti, nel riferimento di una linea: distanza lungo la linea, distanza di lato, quota |
| `elevation.py` | il prospetto di un acquedotto o di un ponte visto dai due lati: quali celle sono piene e quali aperte (`read`), poi il disegno (`draw`) |
| `aqueduct.py` | le linee di acquedotti e muri, da OSM e dalla sola forma, e dove stanno i due lati del muro |
| `bridges.py` | i ponti di OSM: linee e rampe, impalcati con i loro bordi, piloni |
| `structures.py` | acquedotti e ponti dalla misura (`survey`, in cache) ai solidi (`build`) |
| `plan.py` | piano di stampa: scala, dettaglio, edifici, rilievi, ponti, strade, acqua, alberi, piastrelle |
| `fuse.py` | tutta la geometria solida con Manifold: booleane, fusione, taglio, STL, verifica |
| `ui.py`, `ui.html` | server locale (solo 127.0.0.1) e pagina: opzioni, avanzamento, interruzione, anteprima 3D |
| `viewer.js` | vista 3D dei pezzi, comune a `ui.html` e `preview.html`: quote in millimetri a pezzi uniti, nome dei file a pezzi separati |
| `check_openings.py` (fuori dal pacchetto) | prova per chi sviluppa: attraverso le arcate degli STL finiti si vede? |

## Edifici

Un solo metodo per tutti i tetti (`roof.py`). Si misurano i piani sulla superficie superiore della mesh; linee dritte dividono il contorno, all'intersezione dei piani dove si incontrano (colmi, displuvi) e altrove parallele ai muri; ogni pezzo prende il piano che spiega meglio le sue quote. Ogni metro di bordo ha un prezzo: una parte in più esiste solo se toglie più errore di quanto costa. Il terreno è uno dei piani: un cortile resta aperto anche se OSM non lo disegna, e uno che OSM disegna è profondo quanto mostra la mesh (sui tetti molti sono terrazze).

Il metodo di prima provava tre ricostruzioni in cascata e accettava la prima già con il 60% dei punti giusti. Sbagliava in modi riconoscibili: torrini delle scale spariti, terrazze incassate trasformate in pozzi, cortili di OSM scavati sempre fino a terra, ali basse alzate fino al corpo principale, padiglioni degli edifici a L appiattiti, alberi sopra i tetti stampati come torri, tetti grezzi pieni di bozzi. Differenza di quota tra modello e mesh, dentro i contorni a più di un metro dai muri, pesata sull'area (640 mm, parametri predefiniti; nella media un errore oltre 3 m conta 3), prima → ora:

| Cattura | Edifici confrontati | Entro 0,5 m | Entro 1 m | Oltre 2 m | Errore medio |
|---|---|---|---|---|---|
| 13 novembre 2026 | 157 | 79% → 91% | 89% → 94% | 6,5% → 3,2% | 0,41 → 0,22 m |
| 26 dicembre 2026 | 323 | 80% → 89% | 89% → 94% | 7,2% → 3,7% | 0,41 → 0,25 m |

Dentro i cortili di OSM, misurati a parte: entro 0,5 m il 20% → 77% (18 edifici) e il 35% → 75% (22 edifici).

- I contorni di OSM si spostano tutti insieme, dello stesso vettore (al massimo 5 m, cercato in salita sulla mesh): sono disegnati su un'altra immagine. Da 0,6 a 1,7 m quasi ovunque, ma 2,4 a Pescara e 3,1 a Querétaro: con il limite di prima, 1,5 m, restavano fuori posto. Spostarli uno per uno sarebbe inventare.
- Un edificio di OSM che la mesh non mostra (non ancora costruito, o demolito) non copre ciò che sta al suo posto: quello si tratta come se OSM non avesse niente. A Pescara una scuola che è solo in OSM faceva sparire l'edificio che la mesh mostra lì.
- Una parte (`building:part`) che OSM disegna fuori da ogni edificio vale come un edificio (`footprints`), se non è una tettoia, non sta sotto terra e non è sospesa. Sono 3 parti su 1.837 in venti catture, ma a Venezia mancava così il campanile di San Luca, e a Porto due case uscivano in blocchi grezzi.
- Ciò che OSM non ha si modella come un edificio solo se ha un tetto fatto di piani e muri che scendono a terra; il resto (cumuli, terrapieni, chiome lisce) resta rilievo grezzo.
- Il bordo della cattura non è un muro: la striscia di un tetto che prosegue fuori resta un tetto, anche se è stretta. Prima passava per il vicino che si affaccia sul contorno, e a Kyoto un edificio al bordo spariva a metà.
- Provato e scartato: linee a 45 gradi (nessun guadagno); vietare a un piano le celle lontane da quelle su cui è misurato (meno precisione: per questo `REACH` conta solo dove il piano sbaglia).
- Restano imprecisi: gli edifici coperti dagli alberi, le coperture curve che non girano attorno a un asse (volte, vele: diventano piani), i dentini di un metro sui tetti più frastagliati.

## Cupole, guglie e torri

I piani tagliavano piatta una cupola, o la facevano a spicchi, e di una guglia perdevano la punta. `towers.py` aggiunge al tetto i corpi che si alzano attorno a un asse verticale (cupole, cipolle, coni, piramidi, lanterne, minareti, ciminiere, serbatoi). Nessuna forma è data per nota: si legge a fette, come il prospetto di un ponte.

- **Dove si cerca**: le cime da cui la mesh scende da ogni lato, a due scale (3 m per i torrini, 9 per le cupole larghe, che in cima sono quasi piatte); il punto più alto di ogni zona in cui i piani sbagliano di più di 1,5 m; la cima di un contorno che è già tondo, o compatto (`COMPACT`) e più alto che largo. Solo sui contorni degli edifici, di OSM o trovati nella mesh.
- **Fette**: sotto una cima la mesh si taglia ogni mezzo metro. Un punto è dentro se sopra di lui le superfici rivolte in su sono più di quelle rivolte in giù: così anche una cipolla, o un ballatoio che sporge, ha la sua fetta vera, che un raster di quote non può dare.
- **Figure**: ogni fetta diventa il cerchio, il quadrato, l'esagono o l'ottagono, anche allungato, che la copre meglio. Il corpo sono le fette attorno allo stesso asse, finché si allargano in ciò su cui poggia. Dal piede alla cima ha al massimo tre figure (`MOST`: un tamburo, una cupola, una lanterna), come tutti i 522 corpi delle venti catture: a Lussemburgo un palazzo con i balconi ne prendeva cinque, e usciva come una pila di dischi e quadrati. Una cella campanaria aperta è larga quanto i pilastri che la reggono.
- **Quando prende il posto dei piani**: si prova il corpo tagliato a ogni altezza e si tiene quella che toglie più errore. Uno quadrato deve toglierne almeno metà, e almeno 10 cm in media: un padiglione i piani lo fanno già bene. Uno tondo può anche aggiungerne altrettanti, perché i piani, a parità di errore, ne fanno un poliedro con i bordi a gradini.
- **Torri a piani**: di un contorno compatto e più alto che largo (misurato in cima, camini esclusi: a metà del tetto il campanile di un tempio di Kyoto, alto 13,3 m su un lato di 13,6, tornava una scatola) si prova anche ciò che i piani fanno già giusto visto dall'alto, e l'aria sotto ciò che sporge conta come errore, perché un tetto fatto di piani la riempie fino a terra. È così che una pagoda tiene i suoi tetti uno sopra l'altro: prima usciva come una scatola. Valgono anche le palazzine con i balconi tutto attorno e la mansarda. L'aria si conta una volta sola: sotto un corpo già preso è già vuota, e un campanile di Firenze ne prendeva un secondo uguale. Tra tagli quasi alla pari (5%) vale il più basso.
- **Il tetto attorno** si rifà senza il corpo (`without`), o i piani ne terrebbero ancora conto. OSM può essere fuori posto di metri: se la torre di un edificio sta anche sul contorno del vicino, il vicino si rifà senza di lei.
- **Stampa**: ciò che sporge si allarga verso il basso a 45 gradi. Un corpo che al piede è meno di due dettagli minimi (`2 * min_feature ** 2`, a Praga 1,6 m²) resta fuori, e così l'asta in cima a una guglia.
- **Torri isolate**: valgono come edifici anche le aree e i punti di OSM con un `man_made` in `TALL` (ciminiere, fari, minareti, silo, serbatoi). Di un punto OSM non dice quanto è largo: lo dice il corpo che la mesh mostra entro 5 m, e senza corpo non si fa niente (`lone`). Pali della luce, antenne e tralicci restano fuori.
- **Rame**: il verde delle cupole di rame passava per chioma, e il tetto spariva. In media su pochi metri è più chiaro di ogni foglia, e tende al blu dove le foglie tendono al giallo (`scene.py`). Vale anche per i tetti dipinti di turchese. E sopra i 60 m da terra (`TALLEST`) niente è verde: in città quasi nessun albero ci arriva, è il vetro di un grattacielo. A Hong Kong One IFC era una lastra 52 m più bassa del vero.
- **Falde ripide**: un piano oltre i 60 gradi era sempre un muro. Se è largo almeno 2 m ora è la falda di una navata o di una torre, fino a 75 gradi.

Sotto questi corpi, differenza di quota tra modello e mesh prima → dopo queste regole, con il terreno di allora (640 mm, parametri predefiniti; nella media un errore oltre 3 m conta 3), nelle sedici catture di prima della prova alla cieca. A Malta non ce n'è nessuno.

| Cattura | Corpi | Sotto di loro, entro 1 m dalla mesh | Errore medio sotto di loro | Errore medio di tutti gli edifici |
|---|---|---|---|---|
| Lussemburgo | 78 | 49% → 88% | 1,38 → 0,52 m | 0,39 → 0,37 m |
| Londra | 45 | 36% → 85% | 1,75 → 0,56 m | 0,39 → 0,36 m |
| Praga | 40 | 24% → 78% | 2,19 → 0,64 m | 0,33 → 0,29 m |
| Hong Kong | 25 | 54% → 83% | 1,41 → 0,54 m | 0,77 → 0,56 m |
| Montpellier | 21 | 70% → 94% | 0,91 → 0,34 m | 0,22 → 0,22 m |
| Pescara | 20 | 75% → 87% | 0,78 → 0,45 m | 0,35 → 0,34 m |
| Sydney | 18 | 71% → 92% | 0,87 → 0,38 m | 0,30 → 0,29 m |
| Porto | 17 | 78% → 90% | 0,63 → 0,34 m | 0,27 → 0,27 m |
| Firenze | 16 | 70% → 84% | 0,91 → 0,51 m | 0,28 → 0,28 m |
| Segovia | 13 | 65% → 89% | 1,10 → 0,43 m | 0,24 → 0,24 m |
| Querétaro | 7 | 45% → 93% | 1,45 → 0,37 m | 0,22 → 0,21 m |
| Roma, 26 dicembre | 7 | 75% → 95% | 0,62 → 0,23 m | 0,24 → 0,24 m |
| Lisbona | 4 | 0% → 92% | 2,44 → 0,37 m | 0,25 → 0,25 m |
| Mérida | 2 | 57% → 80% | 1,14 → 0,59 m | 0,21 → 0,21 m |
| Roma, 13 novembre | 1 | 77% → 91% | 0,39 → 0,25 m | 0,21 → 0,21 m |
| **Tutte e sedici** | 314 | 57% → 87% | 1,22 → 0,48 m | |

- **Provato e scartato**: cercare anche fuori dai contorni (a Malta 51 corpi, quasi tutti alberi); fermarsi a un piede di un solo dettaglio minimo (a Praga 30 corpi in più, a Lussemburgo 21, a Londra 14, quasi tutti comignoli larghi un metro); accettare un corpo solo se sale più del tetto dei piani (dove la mesh ha un pezzo sospeso, come la lanterna dei fari di Pescara, i piani arrivano già a quella quota con un cilindro); lasciare a ogni fetta un centro più lontano dall'asse (a Pescara tetti comuni diventavano cappelli): la tolleranza cresce solo per le fette più piccole del dettaglio minimo, come la lanterna di un faro; scegliere tra due divisioni del tetto, con e senza corpi.
- **Restano fuori o imprecisi**: i pinnacoli larghi meno di un metro e mezzo (le quattro guglie d'angolo della torre del ponte Carlo); le coperture curve che non girano attorno a un asse, cioè volte, absidi e vele (l'Opera House di Sydney esce a piani, come una roccia); i tamburi larghi e bassi sopra un edificio più grande, con il bordo a gradini; le torri che OSM non ha nemmeno come punto, che restano rilievo grezzo; i passaggi ad arco sotto una torre, che restano pieni.

## Terreno

Prima era ciò che resta sotto un quadrato di 80 m spostato sotto la superficie della mesh. Un quadrato così tocca terra solo nei punti più bassi: su un pendio, una terrazza, un lungofiume o il ciglio di un altopiano il terreno del modello stava metri sotto quello vero, gli edifici sembravano più alti e le strade scendevano in un fosso. Ora da lì si parte soltanto (`bare`). `terrain.py` cammina sulla mesh dove non c'è un muro da scalare: ciò che raggiunge è terreno, alla quota che la mesh mostra, e sotto edifici e alberi un telo teso unisce i pezzi.

Dove una strada di OSM è piatta e scoperta, quota della mesh sopra il terreno del modello, prima → ora (parte dei punti):

| Cattura | Prima, più di 1 m sopra | Ora | di cui più di 3 m |
|---|---|---|---|
| Porto | 50% | 4,4% | 3,2% |
| Kyoto | 36% | 1% | 0,8% |
| Sydney | 29% | 7,5% | 7,2% |
| Londra | 29% | 1,3% | 0,8% |
| Firenze | 28% | 9,7% | 8,2% |
| Malta | 27% | 0,1% | 0,1% |
| Lussemburgo | 26% | 3,6% | 2,9% |
| Lisbona | 24% | 1,8% | 1,2% |
| Segovia | 20% | 0,3% | 0,3% |
| Praga | 19% | 0,8% | 0,4% |
| Roma, 13 novembre | 16% | 0,4% | 0,3% |
| Hong Kong | 15% | 6,2% | 5,2% |
| Roma, 26 dicembre | 13% | 0,4% | 0,3% |
| Istanbul | 12% | 0% | 0% |
| Montpellier | 8,9% | 0,3% | 0,2% |
| Mérida | 7,9% | 0,2% | 0,1% |
| Venezia | 6,8% | 6,6% | 5,3% |
| Pescara | 6,8% | 0,7% | 0,7% |
| Monaco di Baviera | 5,9% | 0,5% | 0,4% |
| Querétaro | 3,6% | 0,5% | 0,4% |

Ciò che resta è quasi tutto strada che passa sotto qualcosa: un ponte, un tetto che sporge, i tendoni di un mercato, una chioma scura. Lì il terreno è giusto, ed è la mesh che mostra altro.

- **Da dove si parte** (`streets`): dalle strade di OSM che non sono ponti né gallerie, nei punti in cui la mesh ne mostra il suolo. Sono quelli a cui si arriva dai più bassi con la pendenza che una strada può avere (10%, 80% sulle scale): ciò che sta più in alto è una chioma, un tetto o un ponte che le passa sopra. A più di 80 m dalle strade (`FAR`), o dove OSM non ne ha, si parte dai punti più bassi.
- **Fin dove si arriva**: finché tra una cella e la vicina ci sono meno di 35 cm (`CLIMB`) e la superficie è liscia (`ROUGH`), per passaggi larghi almeno 1,5 m. Prima si toglie ciò che è più stretto di 5 m (`NARROW`: auto, bancarelle, tombe, cespugli). Dove non passa una strada, un piano che finisce con un salto su metà del bordo è un tetto. Vicino a un ponte e alle sue testate (`DECK`, 15 m) non si cammina su ciò che è alto come lui (`on_bridges`): si passerebbe dalla riva all'impalcato. E a meno di 5 m dalla sua linea ciò che sta più di un metro sopra il terreno (`LOW`) è già rampa: preso per terreno, il fondo della rampa del Ponte del Mare diventava un rialzo della piazza.
- **Aree disegnate**: fuori dal poligono la mesh non c'è, e il quadrato guarda solo ciò che sta dentro (`bare`). Prima la quota del bordo proseguiva fuori: un tetto tagliato dal confine diventava più largo del filtro, il terreno gli saliva fin sotto e l'edificio affondava, a Venezia di 10 m. In 20 aree disegnate a caso dentro cinque catture (Venezia, Lisbona, Firenze, Porto, Monaco) il terreno lontano più di un metro da quello della cattura intera scende dal 28% al 15%, in 24 dentro altre otto dal 21% al 5%. Dove non si vede nessun suolo, come sotto un angolo tutto di case, resta una stima.
- **Edifici**: ci si cammina sopra solo se la mesh non li mostra. Li mostra (`standing`) se sta almeno 2 m sopra il terreno (`LOWEST`, la stessa soglia per edifici, tetti e rilievi) metà della loro parte interna, o un quarto contando solo ciò che non è verde: su un pendio un tetto può cominciare alla quota della strada di sopra.
- **Ciò che nessuna strada raggiunge**: prima si aggiunge ciò che è più basso del telo (cortili, trincee), poi si rifà il telo e si giudica il resto. È terreno anche ciò che è liscio e più basso di un edificio (terrazze, piede dei muri, testate dei ponti), se è grande almeno 10 m² (`YARD`). L'ordine conta: con un giudizio solo, a Roma l'impalcato di via di Centocelle sembrava alto un metro sulla trincea che scavalca, diventava riva e si tappava, e con lui diventavano terreno i capannoni bassi di Mérida.
- **Tettoie, box, tendoni**: ciò che sta più di mezzo metro sopra il telo resta alto com'è, ma non dice niente del terreno attorno. Prima lo diceva, e a Querétaro, dove OSM non ha le case, gli isolati di un piano avevano una gobba di un metro in mezzo e 4.000 m² di case basse sparivano.
- **Il telo** (`sheet`, `joined`): tra i pezzi non si tende la quota ma la correzione al terreno di partenza, che sotto un bosco ha già la forma del pendio. Verso il basso al massimo 2 m: in fondo a un pozzo o al piede di un muro la correzione è di molti metri, ma vale solo lì. Senza questo limite i boschi di Kyoto e di Lussemburgo sprofondavano.
- **Un tetto al piede di un pendio**: il telo teso tra la strada di sopra e quella di sotto può passargli sopra, e a Porto spariva una cantina intera. Lì il terreno sta 2,5 m sotto il tetto (`ROOM`).
- **Lisciatura**: 2 m tra le celle viste, non attraverso un muro; poi mezzo metro su tutto, o i muri di traverso alla griglia avrebbero i denti. Sotto i 20 cm di differenza (`SLACK`, uno strato di stampa) vale il terreno di partenza: le irregolarità della mesh si stamperebbero come macchie.
- **Il fondo della mesh**: i blocchi di Google hanno una faccia orizzontale rivolta in giù, che si vede dai buchi. Nel raster delle quote non conta più (`scene.py`): a Sydney stava 25 m sotto il mare, e la base del modello ne teneva conto.
- **Prova su luoghi inventati**: su 18 (pendii, colline, terrazze, valli, trincee, banchine, isolati larghi 100 m, con e senza strade, case e alberi) il suolo aperto sbagliato di più di un metro passa da 0–63% a zero. Fanno eccezione i gradoni alti 5 m: 52% → 8%.
- **Provato e scartato**: giudicare due volte i piani bassi; una soglia più bassa per il rilievo grezzo, o più severa (mezzo metro, un metro) per ciò che nessuna strada raggiunge, al posto della regola sulle tettoie; chiudere con un filtro lungo le strade; prendere per terreno ogni tratto liscio e lungo; lasciare i buchi fuori dal telo; sfumare la correzione in 20 o 40 m; prolungare il bordo della cattura per simmetria; togliere dalle quote tutte le facce rivolte in giù; escludere dal terreno tutto ciò che sta a 15 m da un ponte ed è alto uguale: alle testate restava una conca di un metro, anche dove accanto al ponte c'è una strada vera (Mérida).
- **Restano imprecisi**: il pendio sotto un bosco fitto, che nessuna telecamera ha visto; le tettoie sotto i 2 m, che diventano un rialzo, come i tetti bassi a livello della strada di sopra (Porto); i gradoni alti 5 m o più senza strade. A Lisbona, 23 villette a schiera hanno il tetto che nella mesh comincia alla quota della strada e finisce a quella dei giardini, senza muri: ora sono suolo, come nella mesh, mentre le scatole di 3–5 m di prima nascevano dal terreno troppo basso.

## Acqua e rive

La mesh mostra male l'acqua: dove la superficie non ha niente da riconoscere sprofonda o si alza di metri. A Pescara il fiume scendeva di 2 m vicino al ponte e il tratto rimasto alla sua quota sembrava un isolotto; le banchine erano sfumate, i moli spariti, le barche stampate come alberi.

- Ogni specchio d'acqua di OSM ha una quota sola (mare, bacini piccoli) o una pendenza sola (fiumi), misurata su tutta la sua superficie. Se meno di metà della mesh sta entro 1,5 m da quella quota, resta com'è. In un'area disegnata conta solo la mesh dentro il contorno, anche per i moli: fuori il raster prolunga la quota del bordo, e un molo che a Londra usciva dall'area prendeva la quota del tetto accanto, una lama alta 26 m. Dove lungo l'acqua non si vede nessuna riva (un canale tra le case, in un'area piccola) la terra parte dalla quota dell'acqua: prima partiva da quella dei tetti. Dove il bordo lascia dell'altra riva solo una striscia più stretta di 2 m (`shown`), conta la quota del punto più vicino dentro la cattura: con quella di una riva vista lontano, in un angolo di Sydney 5 m² di molo salivano 8 m sopra la mesh.
- La riva è quella di OSM, tranne spiagge e frangiflutti che la mesh mostra emersi più in fuori: lì è una soglia di quota, ammorbidita perché su una spiaggia quasi piatta disegnava gradini ad angolo retto. Un molo è largo quanto dice OSM (altrimenti 2,5 m) e alto quanto mostra la mesh o, se è coperto da un edificio, quanto la banchina: a Hong Kong le stazioni dei traghetti finivano sotto il pelo dell'acqua. Barche e onde non si stampano.
- Dighe, pescaie e porte delle chiuse dividono l'acqua: ogni parte ha la sua quota. A Londra i dock stanno 3,7 m sopra il Tamigi, e come acqua sola uno finiva alla quota del fiume.
- L'acqua si toglie dal terreno con una booleana, come le strade: la banchina finisce con un gradino netto.
- Uno scavo più basso dell'acqua non comincia a riva: tra i due c'è una sponda. Abbassa però la base di tutto il modello: a Pescara il cantiere accanto al fiume costa 1,4 mm.
- Una vasca sotto i 10.000 m² (fontane, laghetti) si incide solo se è più bassa del terreno che ha attorno nel modello: una fontana rialzata sopra la piazza ne spunterebbe come un piccolo vulcano.

## Ponti, acquedotti e muri

Prima erano due metodi: uno per l'acquedotto di Roma (archi uguali a passo costante) e uno per i viadotti di Pescara (il buio sotto l'impalcato). Portati altrove davano muri pieni al posto degli archi (Mérida, Segovia, Porto, Lussemburgo) o un errore (Lisbona). Ora la regola è una sola: `aqueduct.py` e `bridges.py` dicono dove passa la struttura e quanto è larga, `elevation.py` ne legge il prospetto dai due lati, `structures.py` lo estrude tra un bordo e l'altro. Nessuna forma è data per nota: archi tondi, ovali, a sesto acuto, due ordini di archi, travate, un arco reticolare escono tutti dalla stessa lettura.

- **Linee**: i ponti sono le linee `bridge` di OSM, su strade, sentieri e ferrovie, con le rampe che ne proseguono; gli acquedotti sono le linee con `aqueduct` in un valore qualsiasi, i canali su ponte, i membri di una relazione che lo dice, e l'asse dei contorni lunghi e stretti. La linea corre spesso accanto alla struttura: la si cerca fino a 8 m di lato per un ponte, 5 per un acquedotto. I sentieri sopra un acquedotto ne fanno parte.
- **Ciò che OSM non ha**: un muro o un acquedotto si trova dalla forma (`unmapped`), se sporge più di 5 m da ciò che ha ai due lati, è largo meno di 5 e va avanti per più di 50. È così che esce l'acquedotto di Querétaro, e con lui le mura di Porto. Deve anche scendere a terra, in un pezzo solo, in punti lontani più di 50 m (`stands`): a Monaco il braccio di una gru usciva come un acquedotto di 72 m, a Hong Kong lo era il bordo di un tetto. Non conta quanto distano gli appoggi, perché la mesh non li mostra tutti: una pergola di Hong Kong spariva o restava secondo i punti presi a caso. Non si cerca dove passa un impalcato alto come un muro, ma accanto ai suoi tratti bassi sì: a Firenze il portico perdeva quattro archi per una strada appena rialzata. Un ponte no: senza la linea `bridge` un impalcato resta terreno o rilievo.
- **Prospetto**: la mesh attorno alla linea si srotola in celle da 25 cm. Una cella è aperta se da un lato non si vede niente, o se tra i due lati resta meno di 60 cm (o di metà dello spessore usuale: un muretto è sottile e pieno); è piena se si vede un muro. Dove qualcosa la copre vale l'altro lato, poi quello che sta sopra. Il suolo si legge al piede di ognuno dei due lati: se sotto un ponte uno dei due è più di 8 m sopra l'altro è una cornice, non terra, e vale l'altro (al ponte Adolphe costava mezzo arco).
- **Reticoli di ferro**: attraverso le maglie ogni lato vede l'interno dell'altro, e tra i due non resta spessore. Una maglia sotto i 6 m² (`MESHES`) è piena come un muro, e una sbarra verticale sottile si allarga a 1,25 m o si perderebbe. Senza questa regola il ponte di Porto era un impalcato senza pile, travata e tiranti.
- **Forma di un'apertura**: se è simmetrica prende quella usuale nella sua arcata, la mediana delle vicine: ciò che cambia da un arco all'altro è ciò che la mesh non ha visto bene. Resta invece come si vede se non è simmetrica in alto, o se con la forma usuale entrerebbe in un'altra apertura.
- **Vuoti che la mesh chiude**: dove nessuna telecamera ha visto attraverso, la mesh tira un telo. Lo si riconosce in tre modi: è più buio dei muri in ombra della stessa cattura (`DARK`, un rapporto e non un valore: dipende dalla luce di quel giorno); pende in fuori come nessun muro fa (`LEAN`); è un'ombra simmetrica che poggia a terra e si ripete lungo la struttura. L'intradosso di un arco pende in fuori anche quando l'arco è aperto: è ciò che ne dà la forma vera.
- **Alberi addosso a un muro**: il colore non basta, a Malta nove decimi dei punti delle chiome non sono verdi. Un muro però è piatto e una chioma no (`FLAT`, quanto concordano le direzioni della superficie entro 2 m). Dove gli alberi nascondono da tutti e due i lati un tratto sotto i 20 m il muro prosegue, a meno che ci si veda attraverso.
- **Impalcato**: piano di traverso, alto e largo quanto nella mesh. Dove una chioma copre il bordo, o il terreno accanto è alla stessa quota, il bordo continua dall'ultimo visto. Una superficie un po' verde e irregolare di traverso è un impalcato con i suoi parapetti se è liscia lungo la linea (`EVEN`: 7 cm, una chioma ne ha di più), altrimenti è una chioma. Sotto un altro ponte (`layer`) la mesh non mostra niente: si va dritti, e ciò che si vede accanto, più in basso dell'impalcato di sopra, non è suo. A Porto il piano basso del ponte Dom Luís usciva come una lastra sul fiume. Un ponte nascosto per più del 90% sotto un altro (`BURIED`) non si fa: ciò che se ne vede sono i pali di quello di sopra. Impalcati affiancati alla stessa quota sono un ponte solo. Una struttura che passa sopra un impalcato finisce su quello, non a terra. Dove per più di 5 m niente nella mesh è alto quanto l'impalcato, l'impalcato non c'è: a Sydney i sentieri degli scalatori proseguivano come travi nel vuoto.
- **Pendenze**: una linea sale al massimo al 12% (`STEEP`), così una chioma sopra la strada non passa per impalcato; al 70% (`STAIRS`) sulle scale e dove un ponte è solo per chi cammina, non sui marciapiedi di una strada (al Tower Bridge uno saliva sul tetto di una cabina, e accanto alla torre usciva un impalcato 3 m sopra quello vero). Senza, le scale dei cavalcavia di Hong Kong e di Sydney uscivano piane e un ponticello a gobba restava alla quota delle sponde, largo il triplo. Una salita così ripida però si deve vedere: dove la mesh non la mostra per più di 10 m (`HIDDEN`) vale la pendenza di una rampa, o a Sydney il sentiero sull'arco scendeva alla strada tagliando l'angolo. Le quote del tratto che OSM segna `bridge` contano dieci volte le altre: una linea che comincia sul marciapiede sotto l'impalcato non lo tira giù. Un ponte sale e poi scende: se le scale tornano a terra e risalgono (più di 2,5 m), la linea passa sopra altre cose, e lì vale di nuovo il 12%. Succede dove OSM è più recente della mesh: a Hong Kong una passerella non ancora costruita usciva come un nastro steso sulle baracche del cantiere. Su circa 200 tratti di ponte delle prove lo fa solo lei.
- **Linee affiancate**: si dividono l'impalcato a metà strada, ma una linea prende la sua parte solo dove la si costruisce davvero; altrimenti quella parte va alla vicina, dove la mesh ne mostra il bordo (`widen`). Un marciapiede che OSM interrompe costava mezza carreggiata alla rampa del Tower Bridge, una strada che passa sotto metà del viadotto di Lussemburgo.
- **Tra le case**: in una calle ciò che sta accanto alla linea, alto e liscio, è un tetto. Il mezzo dell'impalcato non si cerca quindi sopra le case (`track`), e dove la mesh non mostra la strada tra due case vicine non mostra nemmeno il ponte (`roofs`). A Venezia c'erano 1,8 km di impalcati ad altezza di tetto; ne resta uno di 26 m, al bordo della cattura. La larghezza si porta avanti dal mezzo dell'impalcato e non dalla linea, che può cambiare lato.
- **Edifici**: una linea che non esce mai da un edificio più largo di un ponte (16 m) è un suo piano, non un ponte, a meno che OSM chiami ponte anche l'edificio, come agli accessi del Tower Bridge. Un `building=bridge` è il contorno del ponte: senza, l'arco di Rialto usciva chiuso. Senza queste regole il terminal dei traghetti di Hong Kong diventava un impalcato sui pilastri. Dove una linea attraversa un edificio la mesh mostra il tetto, non la passerella (`roofs`): quel tratto non si modella. A Hong Kong una passerella prendeva la quota di un grattacielo di 137 m. Sotto un impalcato la mesh mostra solo l'impalcato: la parte di un edificio che ci finisce sotto si toglie, a meno che lì la mesh mostri una casa accanto, più alta dell'impalcato (`hidden`). Allora è il bordo misurato che ci entra, e la casa resta intera: prima il ponte ne mangiava una quarantina, in otto delle tredici zone di prova (a Praga 90 m² su 309).
- **Case sui ponti**: restano, se almeno un quarto del loro contorno sale più di 2 m sopra l'impalcato (`carried`), e la larghezza del ponte la dà allora il suo contorno in OSM. Un quarto e non metà, perché OSM disegna spesso due torri come un contorno solo, con la strada in mezzo: così si perdevano due dei quattro piloni di Sydney e i pinnacoli di una torre del Tower Bridge. Ciò che sale poggia sull'impalcato, il resto a terra accanto a ciò che il ponte nasconde (`on_deck`). La quota dell'impalcato è quella di ogni punto, e la base della casa sale con lui, un gradino ogni mezzo metro: con una quota sola il muro della Ribeira a Porto si tappava le arcate, e su un ponte a gobba con le botteghe, come quello di Rialto, l'arco si riempiva per più di metà (provato su un ponte inventato: ora resta tutto aperto).
- **Edifici che sono un muro**: OSM disegna spesso un acquedotto, o un portico, anche come edificio, che pieno com'è gli chiuderebbe gli archi. Il muro prende allora il posto delle case nella sua striscia (`beside`): si tolgono anche i bordi che ne restano ai lati, fino a 2 m dal muro, o fino a 4 dove la mesh non mostra niente di costruito. Una casa che sale più del muro resta intera, una che gli si appoggia comincia dal muro. Prima si toglieva solo un contorno che stava nel muro per più dell'80%: quello dell'acquedotto di Segovia prosegue fuori dalla cattura, si fermava al 73%, e il modello finito era un muro pieno, anche se il prospetto era giusto. `building=no` vuol dire che non è un edificio (a Firenze il Corridoio Vasariano, a Porto le porte demolite).
- **Pile**: una pila si vede perché interrompe il vuoto, anche se è larga mezzo metro. Se si perde nell'ombra vicino a terra la si prosegue fino in fondo, purché sia già lunga; ciò che non arriva a terra e non è lungo si toglie.
- **Rampe che tornano su se stesse**: il prospetto è uno solo, ma dove la pianta si sovrappone il solido si divide in tratti (`stretches`), altrimenti si interseca da sé e lo STL non è chiuso.
- **Rampe che arrivano a terra** (`track`): accanto a un ponte il suolo è liscio come l'impalcato, e una linea disegnata un po' fuori posto ci cadrebbe: per questo vicino a terra una linea paga. Ma una rampa a terra ci arriva davvero, e se accanto ha un altro impalcato, una terrazza o alberi, ci saltava sopra: a Pescara, in fondo alla rampa del porto, uscivano 74 m di impalcato falso a 10 m da terra, e la discesa del Ponte del Mare piegava di lato sulla pedana della piazza e risaliva. Si cerca quindi anche il percorso che non paga. Dove i due si separano si prende questo, tratto per tratto, se resta più vicino alla linea di OSM, se lì tocca terra mentre altrove il ponte sta più di 2 m in alto, e se del ponte intero non si vede meno di prima. Succede in 13 posti: Pescara, Lisbona, Venezia, Sydney, Lussemburgo, Mérida. Provato e scartato: senza la condizione della vicinanza (a Lisbona un viadotto scendeva per 78 m sul suolo che ha accanto, a Venezia un ponte finiva nel canale); giudicare ogni tratto da solo (l'Harbour Bridge cadeva in mare); dare ogni posto alla linea più vicina (il Ponte del Mare è disegnato 4–7 m fuori posto, e si spezza).
- **Ponti bassi** (`standing`): un ponte è tale se la maggior parte di ciò che la mesh ne mostra sta più di un metro sopra il terreno (`LOW`): più in basso è una strada. Si giudica ogni ponte da solo. Prima contavano 2 m e la linea intera, e a Venezia, dove i ponti sono bassi, con il terreno giusto ne restavano 42, ora 56. Provato e scartato: accontentarsi di un decimo in alto. A Hong Kong una passerella aperta nel febbraio 2026, che la mesh non ha ancora, correva sul tetto di un capannone che OSM non ha; a Venezia, accanto a un ponte piatto, usciva una rampa curva sugli alberi.
- **Testate**: dove alla fine di un ponte il terreno del modello resta più basso della strada vera (sotto gli alberi, o dove sopra non si può camminare) la strada scende al 12% (`STEEP`) finché tocca terra, un edificio o un altro tratto (`landed`), mai sopra ciò che la mesh mostra; se la mesh non mostra nessuna rampa, un ponte per chi cammina scende invece ripido come una scala (`STAIRS`). Con il terreno di prima, troppo basso, questi prolungamenti erano la regola: a Lisbona 411 m, a Londra 219, a Mérida 203; ora 92, 46 e 16. Lo scalino resta dove la linea di OSM finisce prima, a un incrocio.
- **Piloni**: i `bridge:support` di OSM che nella mesh salgono almeno 5 m sopra gli impalcati vicini, anche inclinati. Gli stralli no: sarebbero fili di pochi centesimi di millimetro.
- **Stampa**: una campata piana fino a 20 mm ha il soffitto piano e si stampa sospesa; un arco si sostiene da solo. Le più lunghe, e quelle tagliate dal bordo di un pezzo, vogliono i supporti: `supports_mm` nel piano, riga "Supports" nella dashboard e "Supporti" nella pagina. Un ponte più lungo di un pezzo ne attraversa uno senza toccare terra: quel tratto resta, si stampa sui supporti e si incolla ai vicini. Prima si toglieva come ogni parte sospesa, e a Sydney mancavano 187 mm di arco.
- **Taglio in pezzi**: i pezzi sono uguali, ma un taglio che passa su un ponte si sposta, entro il piatto, dove ne incontra meno (`divide`): un metro di ponte vale dieci metri di spostamento. Attorno a un pilone si sta larghi 10 m: è inclinato, e la punta che sporge nell'altro pezzo andrebbe persa.
- **Riscontro con i dati pubblicati del Ponte del Mare**: antenna 50 m (misurata 49,8), impalcato largo da 5,95 a 7,42 m (mediana 6,5), campate laterali di circa 30 m (da 26,5 a 33), campata sospesa di 172 m (165 una passerella, 137 l'altra), lunghezza 466 m (458). Le ultime due vengono da una fonte sola.
- **Provato e scartato**: cercare le pile su tutta la larghezza (vede i muri dall'altra parte e chiude campate aperte); dare ogni punto alla linea più vicina anche dove OSM disegna due linee sullo stesso impalcato (bordi a dente di sega); riconoscere gli alberi da quanto guardano di lato (perde i pilastri d'angolo); lisciare o raddrizzare la linea del Tower Bridge, che è un marciapiede e gira attorno alle torri (perde la strada o la basculante); scartare come cornice ogni suolo con un muro sotto (perde archi a Londra) o abbassarlo di quanto basta (perde la travatura a Sydney); rimisurare tutti i bordi quando una linea vicina non si costruisce (allarga il ponte Adolphe sul vuoto, per la pista ciclabile appesa sotto); non guardare affatto accanto a una linea coperta da un altro ponte (perde il viadotto di Lussemburgo, dove i `layer` di OSM non concordano).
- Restano approssimati: lo spessore è uno solo da terra alla cima (un ordine basso più largo di quello alto si perde), le pile sono larghe quanto l'impalcato, l'inclinazione di traverso delle curve si perde, un ponte stretto tra i cespugli può uscire largo un metro o due di troppo, gli impalcati oltre 30 m di larghezza non si riconoscono interi, e dove un viadotto si biforca può mancare un triangolo di pochi metri. Ciò che nessuna telecamera ha visto, o che gli alberi nascondono da tutti e due i lati, resta pieno; una chioma sopra un muro può lasciare un piccolo rilievo. Catene, funi e travature sopra l'impalcato si modellano solo se OSM ci disegna una linea (a Sydney sì, i sentieri degli scalatori). Se il piatto non lascia spazio per spostare il taglio, un pilone a cavallo di due pezzi perde la punta.

## Alberi

`trees` ha tre valori: `trunks` (predefinito: la chioma si aggiunge dopo, stampata a parte o con la penna 3D), `crowns`, `none`.

- I tronchi da soli stanno sui picchi del verde. Con le chiome (`plan.crowns`) gli alberi stanno invece dove il verde è più largo, poi in ciò che resta libero: posti e numero sono quindi diversi. Una chioma per ogni picco copriva il 52% del verde sopra i 3 m, così il 73% (13 novembre, 640 mm); il 94% della superficie delle chiome cade su qualcosa che nella mesh è alto più di 2 m.
- Altezza e larghezza sono misurate, la forma no: sotto un cono a 45 gradi, che si stampa senza supporti, sopra una cupola. Resta scoperto almeno un quarto del tronco, quindi una chioma molto larga e bassa si restringe.
- Una chioma si ferma al muro più vicino: non copre i tetti.
- Una chioma a cavallo di due pezzi resta solo dove è attaccata al tronco o a un'altra: la fetta sospesa nell'altro pezzo si toglie, come ogni parte sospesa.
- Sotto 1,5 volte la larghezza del tronco (3 mm con l'ugello da 0,4) la chioma non si fa: alle scale piccole spariscono gli alberi stretti.

## Convenzioni e vincoli

- Coordinate di lavoro: metri, x est, y nord, z su, origine al centro del riquadro. Il GLB è x est, y su, z sud. OSM si proietta con lo stesso frame sferico di Aleph (`capture.lonlat_to_enu`).
- Tre parametri di stampa governano tutto: larghezza del modello, ugello, piatto. Da essi derivano scala, dettaglio minimo (2 passate di ugello) e piastrelle. Ciò che è sotto il dettaglio minimo si toglie, non si approssima.
- Gli STL sono in millimetri, fondo piano su z = 0, e devono superare `check_stl`: zero spigoli aperti, condivisi da più di due facce o orientati male.
- Le booleane sui solidi di stampa si fanno solo con `manifold3d`.
- `params.py` è l'unica descrizione dei parametri (valore predefinito, aiuto, etichetta, unità, scelte, gruppo, controlli). L'aiuto si legge anche nella dashboard, sotto il campo, e gli errori usano l'etichetta. Un'opzione nuova si aggiunge a `Options`: riga di comando, comando e schermata di Aleph la ricevono da soli; va aggiunta a mano solo in `ui.html`. Le chiavi dei metadati sono quelle di `alephgeo.plugins.option`. Il file non deve importare niente di pesante, perché Aleph lo legge a ogni avvio.
- Il codice e i messaggi di log sono in inglese; i testi dell'interfaccia in italiano. L'avanzamento è un dato, non testo da interpretare: `progress(fase, fatti, totale)`. `STAGES` in `ui.py` traduce le fasi; una fase che non c'è compare in inglese.
- Il calcolo si interrompe in due modi: dall'interfaccia, che lo esegue in un processo figlio (`ui.child`), uccidendolo; da Aleph, con un'eccezione sollevata da `progress` (un `KeyboardInterrupt`: non catturare mai `BaseException` nel calcolo). `progress` va quindi chiamato spesso; oggi il silenzio più lungo è di circa 8 secondi (Pescara; molto di più se il computer è saturo). In entrambi i casi ogni scrittura deve reggere a un'interruzione in qualsiasi punto. Cache e `plan.json` si scrivono con un nome provvisorio e si rinominano; `build.json` si cancella prima di toccare la cartella e si riscrive per ultimo. Una cartella `print_<tag>` vale come finita solo se lo contiene.
- Controlli dopo il taglio (`fuse`, per ogni pezzo): una parte tagliata dal bordo si tiene solo se la sua impronta è larga almeno il dettaglio minimo in qualche punto, altrimenti si toglie da quel pezzo; ciò che dopo la fusione non è unito al solido principale (sospeso) si toglie, tranne il tratto di un ponte che passa da un pezzo all'altro senza toccare terra (`goes_on`). Il modello diviso quindi non è il pezzo unico segato: `build.json` elenca in `removed` cosa è stato tolto, dove e perché.
- Le parti di un edificio devono fondersi in un solido solo, quindi avere gli stessi vertici sui muri in comune: `roof` le semplifica tutte insieme (`coverage_simplify`) e `fuse.prism` porta la faccia superiore sul piano invece di tagliarla. Semplificarle una per una, o tagliarle con `trim_by_plane`, lascia fessure di un millimetro e STL non chiusi.
- Manifold calcola solo quando serve e unisce tutto in una volta: in `fuse` la domanda `is_empty()` tra le parti e i balconi non è superflua, obbliga a unire prima le parti.
- Due solidi che si toccano solo lungo uno spigolo danno uno spigolo con quattro facce, che uno slicer legge come non chiuso: `fuse` lo avvolge con un filo di 0,1 mm finché non ce n'è più. Prima toglie le lame senza spessore, dove un tetto ripido muore contro un muro: in precisione singola le due facce hanno gli stessi vertici, che si uniscono, e si cancellano a vicenda. Avvolte con il filo anche quelle, un pezzo di Lussemburgo restava non chiuso.
- Il terreno segue la mesh, e le sue irregolarità raddoppiavano i triangoli: il solido si semplifica di 2 centesimi di millimetro (`FINE`), un ottavo di strato. Volume uguale, file di prima.
- I pezzi si scrivono con un nome provvisorio e sostituiscono quelli di prima, tutti insieme, solo a modello finito: un calcolo fallito o interrotto lascia intatti gli STL precedenti. In quel momento si tolgono anche i pezzi di un altro piatto e la vecchia anteprima; altri file nella cartella non si toccano.
- `manifold3d` è fissato alla serie 3.x (`pyproject.toml`): la 4.0 ha riscritto la parte 2D e tolto `FillRule`. Per passarci vanno riconfrontate le impronte.
- Un'area disegnata (poligono in `manifest.json`) si taglia lungo il contorno, `outline` in `plan.json`: fuori non c'è mesh e riempirla sarebbe inventare. Per un rettangolo `outline` è nullo.
- Ogni edificio si calcola da solo, senza niente in comune con gli altri (il seme casuale di `facade.samples` è fisso): ricostruito con `--only` è uguale a quello del modello intero. Un'eccezione sola: se sul suo contorno sta la torre di un vicino, nel modello intero si rifà senza di lei.
- I dati riassuntivi di `plugin.py` sono in ASCII: il comando li stampa, e certi terminali non mostrano altro.
- L'anteprima è WebGL2 scritto a mano e la pagina non carica nulla dalla rete: niente librerie JavaScript esterne. `viewer.js` scrive solo numeri e nomi di file, perché serve una pagina in inglese e una in italiano; i colori li dà la pagina, e in `preview.html` sono quelli di Aleph.
- Windows + PowerShell. Codice minimale, nessuna retrocompatibilità, test solo se servono davvero (come in `AGENTS.md` di Aleph).

## Principi

- **Non inventare.** Ogni elemento deve avere un supporto misurato (mesh, texture, OSM). La regolarizzazione è ammessa se dichiarata e guidata dalle misure.
- **Un ripiego solo, e dichiarato**: dove la mesh non mostra nessun piano, un blocco piatto alla quota mediana, con il motivo in `buildings_report.json`.
- **Verificare il file finale, non la geometria in memoria.** Dichiarare sempre cosa non è stato verificato.
- **Confrontare dopo ogni modifica al calcolo**: gli STL di una cattura nota devono restare identici, o la differenza va spiegata.
- Niente remesh, smoothing o decimazione dell'intera scena.

## Prove nel mondo

Le regole su ponti, acquedotti e porti erano nate su Roma e Pescara. Per vedere se valgono altrove il 26 dicembre 2026 sono state fatte altre 13 catture, solo mesh e OSM, in `D:\pyforge\Aleph\captures-mondo` (con i modelli già pronti; si può cancellare). Le regole di allora non reggevano: Mérida, Segovia, Porto e Lussemburgo avevano muri pieni al posto degli archi, Lisbona dava un errore. Sono state riscritte, una sola lettura del prospetto al posto di due metodi.

Le prime sette catture sono servite a trovare i difetti. Le altre sei sono state guardate solo a regole scritte, e il loro primo risultato è la misura onesta di quanto reggono altrove: Montpellier e Praga giuste, un difetto ciascuna Malta (alberi presi per muro), Sydney (piloni inventati) e Londra (un pezzo non chiuso), Querétaro senza acquedotto, che in OSM non c'è. Poi hanno guidato le correzioni anche loro, e su queste sedici sono nate le regole per cupole e torri.

**Prova alla cieca** del 27 dicembre 2026: a codice congelato sono state scelte, scaricate e calcolate quattro città mai viste. Il primo risultato, senza toccare niente:

| Città | Giusto al primo colpo | Sbagliato |
|---|---|---|
| Monaco di Baviera | cipolle, guglie e cupole: undici cime, tutte entro 0,8 m dalla mesh | una gru come acquedotto di 72 m |
| Venezia | San Marco con le cinque cupole (le cime da 0,7 a 5,2 m più basse, per le croci) e i campanili | 1,8 km di impalcati falsi sopra le calli, ad altezza di tetto; l'arco di Rialto chiuso; il campanile di San Luca mancante; un muro falso di 52 m |
| Kyoto | i tetti dei templi | le pagode e la porta del tempio erano scatole |
| Istanbul | niente | il calcolo si fermava con un errore: un ponte di OSM che la mesh non mostra. Lì Google ha solo il terreno, e 891 edifici su 902 mancano |

Tutto questo è corretto, con regole che valgono ovunque. Lo stesso giorno, dopo la prova, è stato rifatto il terreno (vedi "Terreno"): ponti e rampe sono meno di prima perché molti erano strade su un terreno troppo basso. 202 edifici che la mesh mostra, e che mancavano, sono tornati; 63 non si fanno più, quasi tutti piatti nella mesh o strisce al bordo. Ma ora anche queste quattro hanno guidato il codice: per la prossima prova alla cieca servono posti nuovi, e minareti e cupole ottomane non si sono mai visti in una cattura vera. La mappa delle quattro viene dall'API di OSM, solo per il riquadro: Aleph avrebbe scaricato 1,9 GB di estratti regionali.

| Cattura (`captures-mondo\aleph-20261226T…`) | Cosa mette alla prova | Nel modello |
|---|---|---|
| Mérida `170010Z` | acquedotto romano in rovina a tre ordini, ponte romano | 620 m di acquedotto con 31 aperture, 6 ponti e rampe |
| Segovia `170020Z` | acquedotto a due ordini tra le case | 714 m, 125 aperture, i due ordini distinti; una, bassa, resta coperta in fondo al muro |
| Lussemburgo `170442Z` | ponte Adolphe, viadotto della Passerelle, valle ripida | 16 ponti e rampe per 719 m; il ponte Adolphe con gli archetti sopra l'arco |
| Lisbona `170505Z` | Águas Livres, archi a sesto acuto alti 65 m | 700 m di acquedotto con 10 aperture, 12 ponti e rampe per 938 m |
| Hong Kong `170915Z` | porto, moli, passerelle sopraelevate | 34 ponti e passerelle per 1.894 m; una pergola di 72 m trovata dalla forma |
| Porto `170949Z` | Dom Luís I, arco in ferro a due piani | arco, pile e due impalcati; 106 m di mura medievali trovati dalla forma |
| Montpellier `171301Z` | Saint-Clément, arcate piccole sopra le grandi | 730 m, 212 aperture |
| Firenze `171351Z` | Ponte Vecchio con le case, lungarni | 5 ponti per 283 m; i lungarni ora sono terreno, con la loro banchina; il portico del Corridoio Vasariano, trovato dalla forma, con 15 aperture |
| Praga `171835Z` | ponte Carlo, isola di Kampa | 14 archi del ponte Carlo; un muro di giardino di 130 m trovato dalla forma |
| Sydney `171902Z` | Harbour Bridge, arco reticolare sopra la strada | arco, tiranti, piloni e viadotti, 40 linee per 4.589 m; 6 pezzi, un tratto dell'arco si stampa sui supporti e si incolla |
| Londra `172242Z` | Tower Bridge, dock con le chiuse | 14 ponti e rampe per 763 m; torri e bastioni, non le catene |
| Malta `172456Z` | acquedotto Wignacourt tra gli alberi | 753 m, 50 aperture |
| Querétaro `172507Z` | acquedotto che OSM non ha | 768 m, 40 aperture, trovato dalla sola forma |
| Venezia, 27 dicembre `095330Z` | cupole di San Marco, Rialto, calli e canali | 55 corpi di cupole e campanili, 56 ponti; Rialto con l'arco aperto e le botteghe |
| Monaco, 27 dicembre `095314Z` | cipolle della Frauenkirche, guglie gotiche | 92 corpi, nessun ponte |
| Kyoto, 27 dicembre `095629Z` | pagode, tetti curvi, collina con gli alberi | 30 corpi; le pagode con i loro tetti |
| Istanbul, 27 dicembre `095234Z` | un posto che Google non ha in 3D | solo strade, acqua e un edificio, con l'avviso |

Con i parametri predefiniti tutti i pezzi di tutte e venti sono chiusi. Ogni zona è stata confrontata con la mesh, vista accanto e quota per quota, ma non basta: un'apertura letta bene può finire coperta da altro. Per questo `python check_openings.py CATTURA …` guarda attraverso ogni apertura negli STL finiti, e dice quante sono aperte; va rilanciato dopo ogni modifica a queste regole. Ha trovato lui l'acquedotto di Segovia pieno, dopo che le immagini erano sembrate a posto. Le aperture contate comprendono i vuoti tra le pile e tra i sostegni: non sono il numero degli archi. Il ponte Carlo ne ha 16 pubblicati e il modello ne mostra 14.

## Stato e limiti noti

- Provato su venti catture vere, tutti i pezzi chiusi: due della stessa zona di Roma, con un acquedotto (13 novembre 2026, 673 x 465 m; 26 dicembre 2026, 1000 x 700 m), Pescara, con porto canale, Ponte del Mare e viadotti (26 dicembre 2026, 1772 x 1482 m), e le diciassette di "Prove nel mondo". Con il terreno nuovo sono state rifatte anche altre misure: Londra con ugello da 0,8 e senza alberi, Praga con ugello da 0,2, Hong Kong con ugello da 0,6 e le chiome, Segovia in un pezzo solo, Lussemburgo largo 300 mm, Firenze con le chiome su un piatto da 220x220 (12 pezzi). E quattordici aree disegnate da 1.156 a 89.600 m²: una a U, un triangolo, una attorno a un canale largo quanto le case ai lati, due di sola acqua, altre senza edifici, senza strade o senza niente in OSM. Tutte chiuse. Prima di questo lavoro erano state provate, e chiuse, anche due catture disegnate attorno ai ponti, un rettangolo piccolo (1:198) e una senza acquedotto.
- Impronte di riferimento (primi 16 caratteri dello SHA-256) con i parametri predefiniti, uguali con Python 3.12 e 3.13 (con la 3.13 è stata rifatta solo la prima). Roma, 13 novembre: `tile_r1_c1` 516b51d14f0889a6, `tile_r1_c2` 0f86b4a46183bd2d, `tile_r2_c1` ba1ad0500e2c5847, `tile_r2_c2` 915396df01eb4b3f. Roma, 26 dicembre: `tile_r1_c1` dece8cad995db7de, `tile_r1_c2` a2faf4542965ecbd, `tile_r2_c1` 877ff7fe63f2b2b4, `tile_r2_c2` d59d8f3db929d3f3. Pescara: `tile_r1_c1` 883406ebc2ea9530, `tile_r1_c2` a8de1fef629108d4, `tile_r2_c1` d135a1f6b31e8ecb, `tile_r2_c2` b3cb4dd8ba12644f. Con il terreno nuovo sono cambiate tutte, perché cambia la quota di ogni cosa.
- Tempi da zero con i parametri predefiniti: a computer quasi libero Roma del 13 novembre 82 secondi, Roma del 26 dicembre 147, Pescara 363; due calcoli alla volta, le altre da 31 a 285. Un calcolo occupa 2-3 GB: due insieme su un computer già pieno rallentano tutto. Le cache valgono per qualunque opzione; gli edifici si rifanno a ogni calcolo.
- Dove il modello non assomiglia ancora alla mesh, visto nelle prove nel mondo:
  - i tetti dipinti o piantati di verde passano per alberi, e se non resta nessun piano esce un blocco alla quota mediana. Succede a 32 edifici su 8.393 (sopra i 50 m²). Al terminal dei traghetti di Hong Kong mancano così i volumi di cemento tra le aiuole;
  - le coperture curve che non girano attorno a un asse escono a piani: l'Opera House di Sydney sembra una roccia; i portici e i passaggi ad arco sotto un edificio sono pieni, tranne quelli abbastanza stretti e lunghi da essere trovati come muro (il Corridoio Vasariano a Firenze, che però esce largo 4 m invece di 6), le nicchie profonde di un muro sottile escono come aperture (la cinta della Torre di Londra);
  - dove la mesh di Google è piatta le case mancano (`skipped`): a Lisbona un quartiere di circa 190 edifici, a Istanbul 901 su 902. Se ne mancano più di quante ce ne sono il risultato lo dice (`Warning`);
  - a Venezia il Ponte dei Sospiri, coperto e chiuso tra due palazzi, non c'è, e sulle cupole di San Marco le croci si fermano a metà, perché sono più sottili di ciò che si stampa; a Monaco la navata della Frauenkirche, un tetto solo e molto ripido, esce a toppe; a Kyoto la pagoda di Yasaka ha quattro dei suoi cinque tetti: il più basso si fonde con la base.
- Nessuno STL è stato aperto in uno slicer da questo strumento; lo fa l'utente.
- L'eseguibile è stato provato solo su questo computer (Windows 11), che ha anche Python installato: manca la prova su una macchina pulita.
- Le incisioni (0,16–0,32 mm) si vedono poco nell'anteprima.
- La finestra di scelta della cartella (tkinter, processo a parte) è verificata fino all'apertura, non con una scelta reale.
- L'eseguibile in `dist\` è precedente al plugin e a queste modifiche: va ricostruito. La costruzione è stata provata in una cartella temporanea, con riga di comando, pagina e interruzione.
- Repository git locale, senza remoto: per citarlo nella richiesta di pull ad Aleph va pubblicato. Non ci sono test: la verifica è il confronto delle impronte e, per le arcate, `check_openings.py`.
